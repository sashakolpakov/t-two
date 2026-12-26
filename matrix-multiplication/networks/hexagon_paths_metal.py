"""Run the 10,240 masked comparison with paths as the only control."""
import argparse
from itertools import product
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import hexagon_masks_metal as base

HERE = Path(__file__).resolve().parent
OUTPUT = HERE/"hexagon-paths"
CONTROL = "masked_classical"
CANDIDATE = "structured"
METHODS = (CONTROL,CANDIDATE)
ORIGINAL_SPEC = base.specification
ORIGINAL_SOURCES = base.sources


def specification(mask,seed):
    # Reuse the validated packed shaders, memory budget and two-method
    # dispatch order. Only the control stages and their maps change.
    plan,shaders,stats,blocks = ORIGINAL_SPEC(mask,seed)
    del plan["methods"]["hs2"],shaders["hs2.metal"],stats["hs2"]
    stages = []
    counts = []
    for g,gates in enumerate(base.groups(mask,False)):
        count = len(gates)
        counts.append(count)
        assert 0 < count <= 60
        source = f"{CONTROL}-{g}.metal"
        shaders[source] = base.shader(gates,g)
        # Keep the same pack and unpack launches, apart from batch size.
        pack,gemm,unpack = plan["methods"][CANDIDATE][3*g:3*g+3]
        stages.extend([dict(pack,source=source,threads=count*base.K**2),
                       dict(gemm,gemm=[base.K,base.K,base.K,count]),
                       dict(unpack,source=source)])
    assert len(counts)==base.Q//2
    plan["methods"][CONTROL] = stages
    plan["order"] = base.live.frozen.ct.rd.orders(METHODS,seed,4)
    stats[CONTROL] = dict(leaf=base.K,batches=counts,products=sum(counts)*base.K**3)
    return plan,shaders,stats,blocks


def sources():
    return ORIGINAL_SOURCES() | {"networks/hexagon_paths_metal.py":base.sm.digest(Path(__file__).read_bytes())}


def compare_original(record,original):
    for key in ("seed","cohort","n","inputs","buffer_bytes","device","driver_sha256","limit"):
        assert record[key]==original[key],key
    for key in ("stats","warmup_hashes"):
        assert record[key][CANDIDATE]==original[key][CANDIDATE],key
    for g in range(base.Q//2):
        key = f"{CANDIDATE}-{g}.metal"
        assert record["shaders"][key]==original["shaders"][key]
    assert record["order"]==[[CONTROL if name=="hs2" else name for name in row]
                             for row in original["order"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run",type=Path,help="new or partially populated output directory")
    mode.add_argument("--check",nargs="?",type=Path,const=OUTPUT,help="audit records without Metal")
    parser.add_argument("--masks",nargs="+",choices=base.MASKS,default=base.MASKS)
    parser.add_argument("--seeds",nargs="+",type=int,choices=base.SEEDS,default=base.SEEDS)
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    directory = args.run or args.check
    if directory.resolve()==base.OUTPUT.resolve():
        parser.error("use a directory separate from the HS2 measurements")
    if args.run:
        directory.mkdir(exist_ok=True)
    with patch.multiple(base, METHODS=METHODS, specification=specification, sources=sources):
        for seed,mask in product(args.seeds,args.masks):
            path = directory/f"m5-{base.N}-{mask}-{seed}.json"
            original = json.loads((base.OUTPUT/path.name).read_bytes())
            if args.run and not path.exists():
                record = base.run(mask,seed)
                compare_original(record,original)
                with path.open("x") as f:
                    json.dump(record,f,indent=2,sort_keys=True,allow_nan=False)
                    f.write("\n")
            else:
                record = json.loads(path.read_bytes())
                compare_original(record,original)
            results = base.check(record,mask,seed)
            print(seed,mask,{k:round(median(v),3) for k,v in record["samples_ms"].items()},
                  results["samples_ms"][CANDIDATE],flush=True)


if __name__=="__main__":
    main()
