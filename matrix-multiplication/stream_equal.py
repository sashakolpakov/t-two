"""Three-way repeat with equal-rank and free-origin controls in all six orders."""
import argparse
from datetime import datetime, timezone
from itertools import permutations
import json
from pathlib import Path
from random import Random
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

import stream_gemm as gs
import stream_control
import stream_maps

METHODS = dict(lita=("original","original"),shear=("free","pinned"),
               equal=("pinned","pinned"))


def orders(seed):
    rng = Random(seed)
    pairs = [x for x in permutations(METHODS) if x<x[::-1]]
    rng.shuffle(pairs)
    result = []
    for method in pairs:
        if rng.randrange(2):
            method = method[::-1]
        result.extend([method,method[::-1]])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packed",type=Path)
    parser.add_argument("--generator",type=Path,default=stream_control.GENERATOR)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--size",type=int,choices=[2048,3072,4096],default=4096)
    args = parser.parse_args()
    if not __debug__ or args.output.exists():
        parser.error("use assertions and a new output path")
    n = args.size
    seed = 708213+n
    prior = json.loads((gs.HERE/f"stream-{n}.json").read_bytes())
    assert seed!=prior["seed"]
    hashes = dict(prior["hashes"],**{"stream_equal.py":gs.digest(Path(__file__))})
    assert all(gs.digest(gs.HERE/s)==h for s,h in hashes.items())
    build = ["clang++","-std=c++17","-O2","-fobjc-arc","-framework","Foundation",
             "-framework","Metal","-framework","MetalPerformanceShaders","native_runner.mm"]
    assert build==prior["build"]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(build+["-o",str(root/"driver")],cwd=gs.HERE,check=True)
        control = (stream_control.load_packed(args.packed) if args.packed else
                   stream_control.generate(args.generator))
        axes = dict(original=control,free=stream_maps.build(0),pinned=stream_maps.build(1))
        (root/"shader.metal").write_text(gs.shader(n))
        gs.operands(root,n,seed)
        batch = prior["batch"]
        plan,stats = gs.make_plan(root,n,axes,METHODS,batch,orders(seed),1)
        (root/"plan.json").write_text(json.dumps(plan,sort_keys=True))
        checks = {v:gs.digest(root/v) for v in plan["buffers"].values() if isinstance(v,str)}
        size = sum(v if isinstance(v,int) else (root/v).stat().st_size for v in plan["buffers"].values())
        print(n,"GEMM, shared MiB",size/2**20,"method orders",plan["order"],flush=True)
        assert size<1400*2**20
        start = datetime.now(timezone.utc).isoformat()
        subprocess.run([str(root/"driver")],cwd=root,check=True)
        end = datetime.now(timezone.utc).isoformat()
        result = json.loads((root/"results.json").read_bytes())
        assert sum(result["buffer_bytes"].values())==size
        assert json.dumps(result.pop("methods"),sort_keys=True)==json.dumps(plan["methods"],sort_keys=True)
        print("GPU ms",result["samples_ms"],flush=True)
        errors = gs.verify(root,n,METHODS)
        result.update(scope=prior["scope"],n=n,rank_pairs=METHODS,stats=stats,batch=batch,seed=seed,
                      start=start,end=end,inputs=checks,build=build,numpy=np.__version__,
                      hashes=hashes,source_sha256=gs.digest(root/"shader.metal"),
                      plan_sha256=gs.digest(root/"plan.json"),errors=errors,limit=gs.LIMIT,
                      products={m:3*(n//1024)**3*stats[a]["widths"][2]*stats[b]["widths"][2]
                                for m,(a,b) in METHODS.items()})
        assert result["products"]["equal"]==result["products"]["lita"]
        for clock in ("samples_ms","submit_ms"):
            assert all(len(row)==6 and min(row)>0 for row in result[clock].values())
            result["median_"+clock] = {m:median(seq) for m,seq in result[clock].items()}
        assert all(gs.digest(gs.HERE/s)==h for s,h in hashes.items())
        with args.output.open("x") as fp:
            json.dump(result,fp,sort_keys=True,indent=2)
            fp.write("\n")
        print(errors,flush=True)
        if not all(v["passed"] for v in errors.values()):
            raise ArithmeticError("accuracy threshold failed, diagnostic saved")


if __name__=="__main__":
    main()
