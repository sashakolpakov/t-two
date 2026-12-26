"""Two-method CUDA tests at Hexagon orders. Every timed pair is followed by its reverse."""
import argparse
from contextlib import chdir
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter

import hexagon_masks_cuda as bench
from hexagon_masks import MASKS, SEEDS

HERE = Path(__file__).resolve().parent


def orders(labels,seed):
    """Two-method specialization of rank_duel.orders(labels,seed,4)."""
    rng = Random(seed)
    order = []
    for _ in range(4):
        names = list(labels)
        rng.shuffle(names)
        rows = [names,names[::-1]]
        rng.shuffle(rows)
        order.extend(rows)
    return order


def run(folder,mask,seed,output,control):
    import timing
    from timing import cp,np
    sys.path.insert(0,str(folder))
    import cuda_trials
    plan = json.loads(Path("plan.json").read_text())
    n = int((plan["buffers"]["a"]//4)**.5)
    assert n in bench.ORDERS and n%1280==0
    meta = timing.guard({10240:9,20480:24}[n])
    keys = ("cuda_trials.py","d2.cu","hs2.cu","plan.json")
    meta.update(mask=mask,seed=seed,n=n,control=control,sources=bench.pins(n,mask),
                runner=timing.digest(__file__),plan_bytes=sum(plan["buffers"].values()),
                original={f:timing.digest(f) for f in keys})
    pool = {l:cp.empty(n*n,"f") for l in ("a","b","out")}
    remaining = {l:size//4 for l,size in plan["buffers"].items() if l not in pool}
    work = cp.empty(sum(remaining.values()),"f")
    pos = 0
    for label,size in remaining.items():
        pool[label] = work[pos:pos+size]
        pos += size
    a,b,out = [pool[l].reshape(n,n) for l in ("a","b","out")]
    methods = {}
    if control=="masked_classical":
        methods[control] = bench.batches(cp,a,b,out,work,mask,False)
    else:
        methods[control] = cuda_trials.build(control,plan["methods"][control],pool)
    methods["structured"] = bench.batches(cp,a,b,out,work,mask,True)
    hashes = {l:sha256() for l in "ab"}
    for label,start,panel in bench.generate(n,mask,seed):
        hashes[label].update(panel)
        (a if label=="a" else b)[start:start+128].set(panel)
    ref = timing.reference(a,b)
    norm = float(cp.linalg.norm(ref))
    def validate(method):
        out.fill(cp.nan)
        method()
        err = timing.check(out,ref,norm)
        if not 0 <= err["relative"] < 2e-4:
            raise ArithmeticError(err)
        return err
    errors = {name:validate(method) for name,method in methods.items()}
    cp.cuda.Stream.null.synchronize()
    order = orders(methods,seed)
    gpu,wall = ({m:[] for m in methods} for _ in range(2))
    start,end = cp.cuda.Event(),cp.cuda.Event()
    for row in order:
        for label in row:
            t = perf_counter()
            start.record()
            methods[label]()
            end.record()
            end.synchronize()
            wall[label].append((perf_counter()-t)*1000)
            gpu[label].append(cp.cuda.get_elapsed_time(start,end))
    replay = {name:validate(method) for name,method in methods.items()}
    if replay != errors:
        raise ArithmeticError("error changed on replay")
    meta.update(order=order,hashes={k:h.hexdigest() for k,h in hashes.items()},
                norm=norm,errors=errors,replay=replay,gpu_ms=gpu,wall_ms=wall,
                pool_bytes=cp.get_default_memory_pool().total_bytes())
    with output.open("x") as f:
        json.dump(meta,f,indent=2,allow_nan=False)
        f.write("\n")
    from statistics import median
    print(n,mask,seed,control,{m:median(v) for m,v in gpu.items()},flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path,help="frozen export for one order")
    parser.add_argument("output",type=Path,help="output directory, skip existing files")
    parser.add_argument("--masks",nargs="+",choices=MASKS,default=MASKS)
    parser.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS)
    parser.add_argument("--controls",nargs="+",choices=("hs2","masked_classical"),default=["hs2"])
    args = parser.parse_args()
    folder,output = args.folder.resolve(),args.output.resolve()
    if not __debug__ or folder.name not in map(str,bench.ORDERS):
        parser.error("enable assertions and give a directory named 10240 or 20480")
    output.mkdir(exist_ok=True)
    with chdir(folder):
        for control in args.controls:
            for seed in args.seeds:
                for mask in args.masks:
                    path = output/f"{folder.name}-{mask}-{seed}-{control}.json"
                    if not path.exists():
                        run(folder,mask,seed,path,control)
