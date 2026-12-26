"""Compare packed and classical products of two block-tridiagonal matrices on Metal."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

import structured_metal as sm
from structured_cubes import pack_gates

HERE = Path(__file__).resolve().parent
OUTER = (4, 6)
TILE = 1024
SEEDS = (29511, 29513)
CYCLES = 2
METHODS = ("structured", "masked_classical", "dense_strassen", "dense_mps")


def circuits(q):
    paths = {(i,h,j) for i,h,j in product(range(q), repeat=3)
             if abs(i-h) <= 1 and abs(h-j) <= 1}
    tiles = [((s,s+1),)*3 for s in range(0,q-1,2)]
    packed = list(pack_gates(paths, tiles))
    classical = [({(i,h):1}, {(h,j):1}, {(i,j):1}) for i,h,j in sorted(paths)]
    assert len(paths) == 9*q-10 and len(packed) == len(paths)-q//2
    for circuit in (packed, classical):
        sm.check_gates(circuit, None, paths)
    strassen = list(sm.gates(2))
    sm.check_gates(strassen, None, sm.support(2, dense_left=True))
    return {"structured": (q, packed), "masked_classical": (q, classical),
            "dense_strassen": (2, strassen)}


def inputs(q, k, seed):
    rng = np.random.default_rng(seed)
    for _ in range(2):
        x = rng.standard_normal((q*k,q*k), dtype=np.float32)
        for i,j in product(range(q), repeat=2):
            if abs(i-j) > 1:
                x[i*k:(i+1)*k,j*k:(j+1)*k] = 0
        yield x


def make_case(root, q, k, seed):
    n = q*k
    a,b = inputs(q,k,seed)
    a.tofile(root/"a.f32")
    b.tofile(root/"b.f32")
    reference = a.astype(np.float64) @ b.astype(np.float64)
    plan = {"buffers":{"a":"a.f32","b":"b.f32","out":4*n*n}, "warmups":2,
            "order":sm.paired_order(seed,CYCLES,METHODS), "methods":{}}
    info = {"suite":"structured", "outer":q, "tile":k, "order":n, "upper":False,
            "right_mask":"band", "seed":seed,
            "input_sha256":{"a":sm.digest(a),"b":sm.digest(b)},
            "maps":{}, "cpu_replay":{}}
    scratch = 0
    for method,(outer,circuit) in circuits(q).items():
        width = n//outer
        maps = sm.transforms(circuit, outer, width)
        msl = sm.shader(maps, outer, width)
        source = method+".metal"
        (root/source).write_text(msl)
        count = len(circuit)
        threads = count*width**2
        scratch = max(scratch,4*threads)
        info["maps"][method] = {"block_products":count, "tile":width,
                                 "msl_sha256":sm.digest(msl.encode())}
        plan["methods"][method] = [
            {"name":"pack", "source":source, "threads":threads, "buffers":["a","b","x","y"]},
            {"gemm":[width,width,width,count], "buffers":["x","y","z"]},
            {"name":"unpack", "source":source, "threads":n*n, "buffers":["z","out"]}]
        replay = sm.cpu_replay(a,b,maps,outer,width)
        info["cpu_replay"][method] = sm.errors(replay, reference)
        del replay
    plan["buffers"].update(dict.fromkeys("xyz", scratch))
    plan["methods"]["dense_mps"] = [{"gemm":[n,n,n,1], "buffers":["a","b","out"]}]
    info["cpu_replay"]["dense_mps"] = sm.errors(a @ b, reference)
    serialized = json.dumps(plan,sort_keys=True).encode()
    (root/"plan.json").write_bytes(serialized)
    info["plan_sha256"] = sm.digest(serialized)
    return info, reference, plan


def benchmark():
    sources = [Path(__file__), HERE/"structured_metal.py", HERE/"structured_cubes.py",
               HERE/"order_three_cubature.py", HERE.parent/"check.py", sm.RUNNER]
    report = {"started_utc":datetime.now(timezone.utc).isoformat(),
              "os":platform.platform(), "numpy":np.__version__,
              "source_sha256":{p.name:sm.digest(p.read_bytes()) for p in sources},
              "cycles":CYCLES, "relative_error_limit":sm.TOLERANCE,
              "build":[*sm.BUILD, "../native_runner.mm", "-o", "runner"], "cases":[]}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        driver = root/"runner"
        subprocess.run([*sm.BUILD,str(sm.RUNNER),"-o",str(driver)], check=True)
        for q,seed in product(OUTER,SEEDS):
            info, reference, plan = make_case(root,q,TILE,seed)
            subprocess.run([driver], cwd=root, check=True)
            raw = json.loads((root/"results.json").read_text())
            assert raw["methods"] == plan["methods"] and raw["warmups"] == 2
            assert not raw["metal_fast_math"] and not raw["mps_allow_reduced_precision"]
            info["gpu_error"] = {}
            for label in METHODS:
                out = np.fromfile(root/(label+".bin"), dtype=np.float32).reshape(reference.shape)
                info["gpu_error"][label] = sm.errors(out,reference)
                del out
            del reference
            info["gpu_raw"] = raw
            info["paired"] = sm.paired_stats(raw, METHODS, ("structured",), plan["order"])
            report["cases"].append(info)
            print(q, seed, info["paired"]["samples_ms"]["structured"], flush=True)
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    report["gpu_status"] = "measured"
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or args.output.exists():
        parser.error("enable assertions and choose a new output file")
    result = benchmark()
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
