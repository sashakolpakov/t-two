"""Test equilateral and signed thirteen-product circuits on an identical Metal queue."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

import structured_metal as sm
import triangle

HERE = Path(__file__).resolve().parent
SEEDS = (29511, 29513)
TILE = 1024
METHODS = ("triangle", "structured", "masked_classical", "dense_mps")


def weighted_maps(k):
    """Store signs in the existing addresses, and one FP32 magnitude per read."""
    triangle.check()
    gates = triangle.gates()
    signs = [[{ij: 1 if x > 0 else -1 for ij,x in form.items()} for form in term]
             for term in gates]
    maps = sm.transforms(signs, 3, k)
    weights = [[], [], [[] for _ in range(9)]]
    for left,right,out in gates:
        for slot,form in enumerate((left,right)):
            weights[slot].append([np.float32(abs(x)) for x in form.values()])
        for (i,j),x in out.items():
            weights[2][3*i+j].append(np.float32(abs(x)))
    for terms,amounts in zip(maps, weights, strict=True):
        assert list(map(len,terms)) == list(map(len,amounts))
    return maps,weights


def weighted_shader(maps, weights, k):
    """Keep the signed packer's index arithmetic and add weights in all three slots."""
    source = sm.shader(maps, 3, k)
    declarations = []
    for label, rows in zip(("left","right","out"), weights, strict=True):
        values = ",".join(f"{float(v):.17e}f" for row in rows for v in row)
        declarations.append(f"constant float {label}_weight[] = {{{values}}};")
    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"Unexpected base shader at {old}")
        source = source.replace(old, new)
    replace("inline float form", "\n".join(declarations)+"\ninline float form")
    replace("int* items, uint row", "int* items, constant const float* weight, uint row")
    for label in ("left","right"):
        replace(f"{label}_items, g)", f"{label}_items, {label}_weight, g)")
    replace("float v = input[", "float v = weight[i] * input[")
    replace("float x=products[", "float x=out_weight[i]*products[")
    return source


def weighted_replay(a,b,maps,weights,k):
    offset = np.arange(k)[:,None]*len(a)+np.arange(k)
    batches = []
    for operand,rows,amounts in zip((a,b),maps[:2],weights[:2],strict=True):
        batch = np.zeros((len(rows),k,k),dtype=np.float32)
        for dest,entries,values in zip(batch,rows,amounts,strict=True):
            for entry,scale in zip(entries,values,strict=True):
                term = scale*operand.ravel()[abs(entry)-1+offset]
                dest += term if entry > 0 else -term
        batches.append(batch)
    products = batches[0] @ batches[1]
    result = np.zeros_like(a)
    for index,(entries,values) in enumerate(zip(maps[2],weights[2],strict=True)):
        i,j = divmod(index,3)
        dest = result[i*k:(i+1)*k,j*k:(j+1)*k]
        for entry,scale in zip(entries,values,strict=True):
            term = scale*products[abs(entry)-1]
            dest += term if entry > 0 else -term
    return result


def make_case(root,k,seed):
    n = 3*k
    rng = np.random.default_rng(seed)
    a,b = [rng.standard_normal((n,n),dtype=np.float32) for _ in range(2)]
    for i in range(3):
        for j in range(3):
            section = np.s_[i*k:(i+1)*k,j*k:(j+1)*k]
            if abs(i-j) > 1:
                a[section] = 0
            if i > j:
                b[section] = 0
    a.tofile(root/"a.f32")
    b.tofile(root/"b.f32")
    reference = a.astype(np.float64) @ b.astype(np.float64)
    info = dict(suite="structured", outer=3, tile=k, order=n, upper=True, seed=seed,
                input_sha256={"a":sm.digest(a),"b":sm.digest(b)}, maps={}, cpu_replay={})
    plan = {"buffers":{"a":"a.f32","b":"b.f32","out":4*n*n}, "warmups":2,
            "order":sm.paired_order(seed,2,METHODS), "methods":{}}
    paths = sm.support(3, True)
    signed = list(sm.gates(3, True))
    classical = [({(i,h):1},{(h,j):1},{(i,j):1}) for i,h,j in sorted(paths)]
    for label,circuit in (("triangle",None),("structured",signed),("masked_classical",classical)):
        if circuit is None:
            maps, weights = weighted_maps(k)
            msl = weighted_shader(maps,weights,k)
            replay = weighted_replay(a,b,maps,weights,k)
        else:
            sm.check_gates(circuit, None, paths)
            maps = sm.transforms(circuit,3,k)
            msl = sm.shader(maps,3,k)
            replay = sm.cpu_replay(a,b,maps,3,k)
        info["cpu_replay"][label] = sm.errors(replay,reference)
        del replay
        count = len(maps[0])
        assert count == (14 if label == "masked_classical" else 13)
        info["maps"][label] = dict(block_products=count,tile=k,msl_sha256=sm.digest(msl.encode()))
        source = label+".metal"
        (root/source).write_text(msl)
        plan["methods"][label] = [
            {"name":"pack", "source":source, "threads":count*k*k, "buffers":["a","b","x","y"]},
            {"gemm":[k,k,k,count], "buffers":["x","y","z"]},
            {"name":"unpack", "source":source, "threads":n*n, "buffers":["z","out"]}]
    plan["buffers"].update(dict.fromkeys("xyz",4*14*k*k))
    plan["methods"]["dense_mps"] = [{"gemm":[n,n,n,1], "buffers":["a","b","out"]}]
    info["cpu_replay"]["dense_mps"] = sm.errors(a @ b, reference)
    serialized = json.dumps(plan, sort_keys=True).encode()
    (root/"plan.json").write_bytes(serialized)
    info["plan_sha256"] = sm.digest(serialized)
    return info, reference, plan


def sources():
    paths = [Path(__file__), HERE/"triangle.py", HERE/"structured_metal.py",
             HERE/"structured_cubes.py", sm.RUNNER]
    return {p.name:sm.digest(p.read_bytes()) for p in paths}


def benchmark():
    report = {"started_utc":datetime.now(timezone.utc).isoformat(),
              "os":platform.platform(), "numpy":np.__version__, "source_sha256":sources(),
              "cycles":2, "relative_error_limit":sm.TOLERANCE,
              "build":[*sm.BUILD, "../native_runner.mm", "-o", "runner"], "cases":[]}
    prior = json.loads((HERE/"structured-m5-large.json").read_bytes())
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        driver = root/"runner"
        subprocess.run([*sm.BUILD,str(sm.RUNNER),"-o",str(driver)], check=True)
        for seed in SEEDS:
            info, reference, plan = make_case(root,TILE,seed)
            original, = (c for c in prior["cases"] if c["upper"] and c["outer"] == 3
                         and c["tile"] == TILE and c["seed"] == seed)
            assert original["input_sha256"] == info["input_sha256"]
            for name in ("structured","masked_classical"):
                assert original["maps"][name] == info["maps"][name]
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
            info["paired"] = sm.paired_stats(raw, METHODS, ("triangle",), plan["order"])
            report["cases"].append(info)
            print(seed, info["gpu_error"], info["paired"]["samples_ms"], flush=True)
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
