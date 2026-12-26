"""Compare two path lists and both frozen Hexagon schedules on identical masked inputs."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from unittest.mock import patch

import structured_cuda as cuda
from hexagon_masks import Q, MASKS, SEEDS, allowed, groups
from structured_metal import transforms, paired_order, digest

HERE = Path(__file__).resolve().parent
ORDERS = (10240,20480)
METHODS = ("structured","masked_classical","d2","hs2")


def generate(n,mask,seed):
    k = n//Q
    rng = cuda.np.random.default_rng(seed)
    for label in "ab":
        for start in range(0,n,128):
            panel = rng.standard_normal((128,n),dtype="f4")
            i = start//k
            for j in range(Q):
                if not (abs(i-j)<=1 if label=="a" else allowed(i,j,mask)):
                    panel[:,j*k:(j+1)*k] = 0
            yield label,start,panel


def group_plans(n,mask,packed):
    k = n//Q
    for g,gates in enumerate(groups(mask,packed)):
        maps = transforms(gates,Q,k)
        code = cuda.kernel(maps,Q,k,None)
        # One thread per element in the current pair of output rows only.
        old = "int row = idx/N"
        assert code.count(old)==1
        code = code.replace(old,f"idx += {2*g*k*n};\n    int row = idx/N")
        yield len(gates),code


def pins(n,mask):
    scripts = ["hexagon_masks.py","hexagon_masks_cuda.py","structured_cuda.py",
               "structured_metal.py","structured_cubes.py","timing.py"]
    return {s:digest((HERE/s).read_bytes()) for s in scripts} | {
        f"{method}-{g}":digest(code.encode())
        for method in METHODS[:2] for g,(_,code) in enumerate(group_plans(n,mask,method=="structured"))}


def batches(cp,a,b,out,work,mask,packed):
    n = len(a)
    k = n//Q
    x,y,z = work[:180*k*k].reshape(3,60*k*k)
    calls = []
    for count,src in group_plans(n,mask,packed):
        module = cp.RawModule(code=src,options=("--fmad=false",))
        pack,unpack = [module.get_function(fn) for fn in ("pack","unpack")]
        size = count*k*k
        operands = [array[:size].reshape(count,k,k) for array in (x,y,z)]
        calls.append((pack,unpack,size,*operands))
    def run():
        for pack,unpack,size,left,right,prod in calls:
            pack((size//256,),(256,),(a,b,left,right))
            cp.matmul(left,right,out=prod)
            unpack((2*k*n//256,),(256,),(prod,out))
    return run


def run(folder,mask,seed,output):
    import timing
    from timing import cp,np
    sys.path.insert(0,str(folder))
    import cuda_trials
    plan = json.loads(Path("plan.json").read_text())
    n = int((plan["buffers"]["a"]//4)**.5)
    assert n in ORDERS and n%1280==0
    meta = timing.guard({10240:9,20480:24}[n])
    meta.update(mask=mask,sources=pins(n,mask),plan_bytes=sum(plan["buffers"].values()),
                original={f:digest(Path(f).read_bytes()) for f in ("cuda_trials.py","d2.cu","hs2.cu","plan.json")})
    pool = {l:cp.empty(n*n,"f") for l in ("a","b","out")}
    remaining = {l:size//4 for l,size in plan["buffers"].items() if l not in pool}
    work = cp.empty(sum(remaining.values()),"f")
    pos = 0
    for label,size in remaining.items():
        pool[label] = work[pos:pos+size]
        pos += size
    a,b,out = [pool[l].reshape(n,n) for l in ("a","b","out")]
    methods = {l:batches(cp,a,b,out,work,mask,l=="structured") for l in METHODS[:2]}
    methods.update({l:cuda_trials.build(l,plan["methods"][l],pool) for l in METHODS[2:]})
    def load(a,b,seed,kind):
        hashes = {l:sha256() for l in "ab"}
        for label,start,panel in generate(n,mask,seed):
            hashes[label].update(panel)
            (a if label=="a" else b)[start:start+128].set(panel)
        return {l:h.hexdigest() for l,h in hashes.items()}
    with patch.object(timing,"generate",load):
        timing.measure(methods,a,b,out,seed,"normal",8,meta,output)
    result = json.loads(output.read_text())
    if not all(0 <= result["errors"][l]["relative"] < 2e-4 for l in METHODS):
        raise ArithmeticError("FP64 check failed")


if __name__ == "__main__":
    from contextlib import chdir
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path,help="frozen export for this order")
    parser.add_argument("mask",choices=MASKS)
    parser.add_argument("seed",type=int,choices=SEEDS)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    if not __debug__ or args.output.exists():
        parser.error("enable assertions and choose a new path")
    path,output = args.folder.resolve(),args.output.resolve()
    with chdir(path):
        run(path,args.mask,args.seed,output)
