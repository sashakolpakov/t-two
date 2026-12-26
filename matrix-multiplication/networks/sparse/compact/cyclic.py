"""Fold the vertex permutations into the original map kernels. Six Lt calls cover 64 paths."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from random import Random
from datetime import datetime,timezone
import sys,os,json,argparse
import tuned,transpose,compare,vertex,variants
import bsr_cuda as bsr

# Output layers j=i, i+1, i+2. The last two calls add to layer i+1.
CALLS=[(0,0,0,16,0),(0,16,16,16,0),(16,17,32,15,0),(31,16,47,1,0),
       (16,1,16,15,1),(31,0,31,1,1)]


def layout(seed):
    a,b,c,groups=bsr.geometry(16,seed)
    rng=Random(seed)
    row,inner,col=(rng.sample(range(16),16) for _ in range(3))
    def slots(edges,x,y,n):
        return [edges.index((x[i],y[(i+d)%16])) for d in range(n) for i in range(16)]
    aa,bb,cc=slots(a,row,inner,2),slots(b,inner,col,2),slots(c,row,col,3)
    used=[]
    paths=[]
    for l,r,o,n,beta in CALLS:
        for i in range(n):
            paths.append((aa[l+i],bb[r+i],cc[o+i]))
            assert (cc[o+i] in used)==bool(beta)
            used.append(cc[o+i])
    assert sorted(paths)==sorted(sum(groups,[]))
    return aa+bb+cc


def code(w,depth,t):
    raw=transpose.source(w,depth) if t else variants.source(w//2,"original" if depth==1 else "two")
    pre,post=raw.split('extern "C" __global__ void recover')
    pre=pre.replace("){",") {").replace(") {",f''',const int *perm) {{
        int hh=blockIdx.y;
        a += (perm[hh ]-hh)*{w*w};
        b += (perm[hh+32 ]-hh)*{w*w};''',1)
    post=post.replace("){",") {").replace(") {",f''',const int *perm) {{
        int hh=blockIdx.y;
        c += (perm[hh+64 ]-hh)*{w*w};''',1)
    return pre+'extern "C" __global__ void recover'+post


def mult(cp,x,y,z,width,gates,t):
    from screen import C,ptr,ref,call
    jobs=[]
    for l,r,o,n,beta in CALLS:
        cfg=tuned.configure(n*gates,width)
        if t:
            call("MatmulDescSetAttribute",cfg.op,4,ref(C.c_int(1)),C.c_size_t(4))
        tuned.configs.append(cfg)
        zp=ptr(z[o].data.ptr)
        jobs.append((cfg.handle,cfg.op,ref(C.c_float(1)),ptr(y[r].data.ptr),cfg.left,
                     ptr(x[l].data.ptr),cfg.right,ref(C.c_float(beta)),zp,cfg.dest,zp,cfg.dest,
                     ref(cfg.options[0].algo),ptr(),C.c_size_t(0)))
    def run():
        stream=ptr(cp.cuda.get_current_stream().ptr)
        for args in jobs:
            call("Matmul",*args,stream)
    return run


def build(cp,a,b,c,seed,method):
    import numpy as np
    depth=method%10
    t=method>=10
    w=a.shape[1]
    width=w//(1<<depth)
    gates=7**depth
    x,y,z=[cp.empty((len(m),gates,width,width),dtype='f') for m in (a,b,c)]
    table=cp.asarray(layout(seed),dtype="i")
    kernel=cp.RawModule(code=code(w,depth,t))
    prep,post=[kernel.get_function(name) for name in ("prepare","recover")]
    kk=np.int32(w//2)
    gemm=mult(cp,x,y,z,width,gates,t)
    def run():
        prep((width*width//256,32),(256,),(a,b,x,y,kk,table))
        gemm()
        post((width*width//256,48),(256,),(z,c,kk,table))
    return tuned.capture(cp,run),x.nbytes+y.nbytes+z.nbytes


def pins():
    return tuned.pins()|transpose.pins()|{"cyclic.py":sha256(Path(__file__).read_bytes()).hexdigest()}


def run(methods,widths):
    from screen import cp,np,call
    rt=cp.cuda.runtime
    data=dict(sources=pins(),card=os.getenv("CUDA_VISIBLE_DEVICES"),tf32=False,
              gpu=rt.getDeviceProperties(0)["name"].decode(),cupy=cp.__version__,numpy=np.__version__,
              runtime=rt.runtimeGetVersion(),driver=rt.driverGetVersion(),
              cublas=cp.cuda.cublas.getVersion(cp.cuda.device.get_cublas_handle()),
              config=tuned.CONFIG,start=datetime.now(timezone.utc).isoformat(),cases=[])
    with patch.object(vertex,"build",build):
        for w in widths:
            for seed in bsr.SEEDS:
                rows=compare.run(cp,seed,w,methods if seed==bsr.SEEDS[0] else methods[::-1])
                for r in rows:
                    method=int(r["method"][1:])
                    r["code"]=sha256(code(w,method%10,method>=10).encode()).hexdigest()
                    data["cases"].append(r)
                cp.cuda.Stream.null.synchronize()
                for cfg in tuned.configs:
                    cfg.close()
                    call("Destroy",cfg.handle)
                tuned.configs.clear()
                cp.get_default_memory_pool().free_all_blocks()
    data["end"]=datetime.now(timezone.utc).isoformat()
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--methods",nargs="+",default=["c1","c2","c11","c12"])
    p.add_argument("--widths",nargs="+",type=int,default=[2048,1024])
    args=p.parse_args()
    assert __debug__ and not args.output.exists()
    results=run(args.methods,args.widths)
    with args.output.open("x") as handle:
        json.dump(results,handle,indent=2,allow_nan=False)
        handle.write("\n")
