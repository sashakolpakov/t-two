"""Separate tetrahedron–Strassen and BILR–Strassen runs on dense order-three inputs."""
from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

import live_metal as live
import structured_metal as sm

HERE = Path(__file__).resolve().parent
SEEDS = (29511,29513)
CANDIDATES = ("tetrahedron","bilr")
CONTROL = "dense_strassen"
TILE = 1024
N = 3*TILE


def sources():
    scripts = [Path(__file__), HERE/"structured_metal.py", HERE/"structured_cubes.py",
               HERE/"order_three_cubature.py", HERE.parent/"check.py", sm.RUNNER,
               HERE.parent/"rank_duel.py", HERE.parent/"deferred_validation.py"]
    return {p.name:sm.digest(p.read_bytes()) for p in scripts}


def prepare(root, seed, candidate):
    # Rebuild and check the exact same dense inputs, gates and generated MSL.
    # Only the chosen pair is included in the native plan or sees a warm-up.
    info, reference, _ = sm.make_case(root,3,TILE,None,seed,2)
    prior = json.loads((HERE/"structured-m5-large.json").read_bytes())
    old, = (c for c in prior["cases"] if c["upper"] is None and c["tile"]==TILE and c["seed"]==seed)
    assert info["input_sha256"]==old["input_sha256"] and info["maps"]==old["maps"]
    path = root/"plan.json"
    plan = json.loads(path.read_bytes())
    labels = (CONTROL,candidate)
    plan["methods"] = {name:plan["methods"][name] for name in labels}
    plan["warmups"] = 1
    plan["order"] = live.frozen.ct.rd.orders(labels,seed,4)
    info["candidate"] = candidate
    for key in ("maps","cpu_replay"):
        info[key] = {name:info[key][name] for name in labels}
    payload = json.dumps(plan,sort_keys=True).encode()
    path.write_bytes(payload)
    info["plan_sha256"] = sm.digest(payload)
    return info,reference,plan


def audit(case,info,plan):
    for key in info.keys()-{"cpu_replay"}:
        assert case[key]==info[key],key
    raw = case["gpu_raw"]
    labels = tuple(plan["methods"])
    assert raw["device"]=="Apple M5" and raw["warmups"]==1
    assert raw["methods"]==plan["methods"] and raw["warmup_order"]==sorted(labels)
    assert not raw["metal_fast_math"] and not raw["mps_allow_reduced_precision"]
    assert raw["buffer_bytes"]==dict(plan["buffers"],a=4*N*N,b=4*N*N)
    assert raw["measured_start_unix"] < raw["measured_end_unix"]
    for name in labels:
        assert case["gpu_error"][name]["sha256"]==raw["warmup_hashes"][name]
        for field in ("cpu_replay","gpu_error"):
            assert 0<=case[field][name]["relative_frobenius"]<=sm.TOLERANCE
    assert case["paired"]==sm.paired_stats(raw,labels,[info["candidate"]],plan["order"])


def benchmark(path,output):
    meta = dict(source_sha256=sources(),relative_error_limit=sm.TOLERANCE,
                driver_sha256=sm.digest(live.engine.dv.driver_source().encode()))
    report = dict(**meta,cases=[]) if output else json.loads(path.read_bytes())
    assert all(report[k]==v for k,v in meta.items())
    sequence = list(product(SEEDS,CANDIDATES))
    if not output:
        assert len(report["cases"])==len(sequence)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        if output:
            live.engine.dv.compile_driver(root)
        for index,(seed,candidate) in enumerate(sequence):
            info,reference,plan = prepare(root,seed,candidate)
            if output:
                subprocess.run([root/"driver"],cwd=root,check=True)
                raw = json.loads((root/"results.json").read_bytes())
                errors = {}
                for name in plan["methods"]:
                    arr = sm.np.fromfile(root/(name+".bin"),dtype=sm.np.float32).reshape(reference.shape)
                    errors[name] = sm.errors(arr,reference) | {"sha256":sm.digest(arr)}
                    del arr
                paired = sm.paired_stats(raw,tuple(plan["methods"]),[candidate],plan["order"])
                report["cases"].append(dict(info,gpu_raw=raw,gpu_error=errors,paired=paired))
            del reference
            audit(report["cases"][index],info,plan)
    if output:
        with path.open("x") as f:
            json.dump(report,f,indent=2,allow_nan=False)
            f.write("\n")
    for candidate in CANDIDATES:
        cases = [c for c in report["cases"] if c["candidate"]==candidate]
        for clock in ("samples_ms","submit_ms"):
            times = {l:[t for c in cases for t in c["gpu_raw"][clock][l]] for l in (candidate,CONTROL)}
            savings = [100*(1-x/y) for x,y in zip(*times.values(),strict=True)]
            print(candidate,clock,{l:median(v) for l,v in times.items()},median(savings),sum(v>0 for v in savings))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output",type=Path)
    mode.add_argument("--check",type=Path,nargs="?",const=HERE/"dense-pairs-m5.json")
    args = parser.parse_args()
    if not __debug__ or (args.output and args.output.exists()):
        parser.error("keep assertions enabled and choose a fresh output file")
    benchmark(args.output or args.check,bool(args.output))
