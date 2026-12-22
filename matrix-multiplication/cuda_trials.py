"""Time the row-major schedule port. Run in an exported directory on NVIDIA."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import time

os.environ["NVIDIA_TF32_OVERRIDE"]="0"
os.environ["CUPY_TF32"]="0"
import cupy as cp
import numpy as np


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(label,steps,pool):
    module=cp.RawModule(path=None,code=Path(label+".cu").read_text(),
                        options=("--fmad=false",))
    tasks=[]
    for step in steps:
        args=[pool[k] for k in step["buffers"]]
        if "gemm" in step:
            b,m,k=step["gemm"]
            x,y,z=args
            tasks.append((cp.matmul,(x[:b*m*k].reshape(b,m,k),
                                     y[:b*k*k].reshape(b,k,k)),
                          dict(out=z[:b*m*k].reshape(b,m,k))))
        else:
            fn=module.get_function(step["name"])
            args.extend(map(np.uint32,step.get("params",[])))
            tasks.append((fn,((step["threads"]//128,),(128,),tuple(args)),{}))
    def run():
        for fn,args,kw in tasks:
            fn(*args,**kw)
    return run


def run(seed,output):
    if output.exists():
        raise FileExistsError(output)
    p=json.loads(Path("plan.json").read_text())
    n=10240
    gpu=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    print(gpu['name'],cp.cuda.runtime.driverGetVersion(),cp.__version__,flush=True)
    pool={key:cp.empty(size//4,dtype=cp.float32) for key,size in p["buffers"].items()}
    a,b,out=[pool[k].reshape(n,n) for k in ("a","b","out")]
    methods={k:build(k,v,pool) for k,v in p["methods"].items()}
    methods["cublas"]=lambda:cp.matmul(a,b,out=out)
    stream=cp.cuda.Stream.null
    rng=np.random.default_rng(seed)
    hashes={}
    for key,x in zip("ab",(a,b)):
        h=hashlib.sha256()
        for i in range(0,n,128):
            panel=rng.standard_normal((128,n),dtype="f4")
            h.update(panel)
            x[i:i+128].set(panel)
        hashes[key]=h.hexdigest()
    ref=a.astype("f8")@b.astype("f8")
    norm=float(cp.linalg.norm(ref))
    errors={}
    for name,method in methods.items():
        out.fill(cp.nan)
        method()
        stream.synchronize()
        err=float(cp.linalg.norm(ref-out))/norm
        print(name,"error",err,flush=True)
        if not err<2e-4:
            raise ArithmeticError(name,err)
        errors[name]=err
    # Both directions of a cyclic ordering give all six permutations.
    from itertools import permutations
    order=list(permutations(methods))
    rng.shuffle(order)
    stamps={k:[] for k in methods}
    wall={k:[] for k in methods}
    start,end=cp.cuda.Event(),cp.cuda.Event()
    for row in order:
        for name in row:
            t=time.perf_counter()
            start.record()
            methods[name]()
            end.record()
            end.synchronize()
            wall[name].append((time.perf_counter()-t)*1000)
            stamps[name].append(cp.cuda.get_elapsed_time(start,end))
        print({k:round(v[-1],3) for k,v in stamps.items()},flush=True)
    print("medians", {k:median(v) for k,v in stamps.items()},flush=True)
    for name,method in methods.items():
        out.fill(cp.nan)
        method()
        if float(cp.linalg.norm(ref-out))/norm!=errors[name]:
            raise ArithmeticError("replay norm changed",name)
    data=dict(n=n,seed=seed,device=gpu["name"].decode(),cupy=cp.__version__,
              driver=cp.cuda.runtime.driverGetVersion(),numpy=np.__version__,
              sources={f:digest(f) for f in ("cuda_trials.py","plan.json","d2.cu","hs2.cu")},
              inputs=hashes,relative_frobenius=errors,order=order,samples_ms=stamps,
              wall_ms=wall,tf32=False)
    with output.open("x") as f:
        json.dump(data,f,sort_keys=True,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("seed",type=int)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    run(args.seed,args.output)
