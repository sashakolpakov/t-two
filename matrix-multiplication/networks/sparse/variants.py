"""Test shared seven-product maps with views or two fused levels on the same block supports."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import bsr_cuda as bsr
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from structured_cubes import STRASSEN

HERE=Path(__file__).resolve().parent
VARIANTS=("original","views","two")
# For each slot these two gates are unmodified views into a source quadrant.
RAW=({2:0,3:3},{1:0,4:3})
MULT=tuple(tuple(g for g in range(7) if g not in row) for row in RAW)


def expr(values, coefficients):
    return "".join(("+" if sign==1 else "-")+x for x,sign in zip(values,coefficients,strict=True) if sign)


def source(k, variant):
    """Fuse two stages within each thread, retaining the first stage in registers."""
    if variant=="original":
        return bsr.KERNEL
    depth = 2 if variant=="two" else 1
    w = 2*k
    s = w//(2**depth)
    assert s*s % 256 == 0
    def offset(pos):
        # Outer quadrant first, inner quadrant second.
        r = sum((v//2)*(w>>(i+1)) for i,v in enumerate(pos))
        c = sum((v%2)*(w>>(i+1)) for i,v in enumerate(pos))
        return r*w+c
    pre = ['extern "C" __global__ void prepare(const float* a,const float* b,float* x,float* y,int unused){']
    post = ['extern "C" __global__ void recover(const float* z,float* c,int unused){']
    for code in (pre,post):
        code.extend([f'const int i=blockIdx.x*blockDim.x+threadIdx.x;',
                     f'const long long p=(long long)blockIdx.y*{w*w}LL+i/{s}*{w}+i%{s};',
                     f'const long long u=(long long)blockIdx.y*{s*s}LL;'])
    for slot,(name,dst) in enumerate((("a","x"),("b","y"))):
        pre.append("{")
        if depth==1:
            vals=[f"{name}[p+{offset((v,))}]" for v in range(4)]
            for j,g in enumerate(MULT[slot]):
                pre.append(f"{dst}[u*5+i+{j*s*s}]={expr(vals, STRASSEN[g][slot])};")
        else:
            for h in range(4):
                vals=[f"{name}[p+{offset((v,h))}]" for v in range(4)]
                for g in range(7):
                    pre.append(f"float t{g}_{h}={expr(vals, STRASSEN[g][slot])};")
            for g in range(7):
                vals=[f"t{g}_{h}" for h in range(4)]
                for j in range(7):
                    pre.append(f"{dst}[u*49+i+{(7*g+j)*s*s}]={expr(vals, STRASSEN[j][slot])};")
        pre.append("}")
    pre.append("}")
    rec = list(zip(*(row[2] for row in STRASSEN)))
    if depth==1:
        vals=[f"z[u*7+i+{g*s*s}]" for g in range(7)]
        for v in range(4):
            post.append(f"c[p+{offset((v,))}]={expr(vals,rec[v])};")
    else:
        for g in range(7):
            vals=[f"z[u*49+i+{(7*g+j)*s*s}]" for j in range(7)]
            for h in range(4):
                post.append(f"float t{g}_{h}={expr(vals,rec[h])};")
        for h in range(4):
            vals=[f"t{g}_{h}" for g in range(7)]
            for v in range(4):
                post.append(f"c[p+{offset((v,h))}]={expr(vals,rec[v])};")
    post.append("}")
    return "\n".join(pre+post)


def view_batch(cp, a, b, x, y, z, groups, k):
    import numpy as np
    from cupy.cuda import cublas
    handle = cp.cuda.device.get_cublas_handle()
    one,zero = np.array(1,'f'),np.array(0,'f')
    steps=[]
    def ptr(i,g,slot):
        if g in RAW[slot]:
            v=RAW[slot][g]
            return (a,b)[slot].data.ptr + 4*(4*i*k*k + (v//2)*2*k*k + v%2*k)
        return (x,y)[slot].data.ptr + 4*(5*i+MULT[slot].index(g))*k*k
    for t,group in enumerate(groups):
        # A batch shares one leading dimension per input.
        for gates in ((0,5,6),(1,4),(2,3)):
            def vector(slot):
                return cp.asarray([ptr(path[slot],g,slot) for path in group for g in gates],dtype=cp.uint64)
            out=cp.asarray([z.data.ptr+4*(7*path[2]+g)*k*k for path in group for g in gates],dtype=cp.uint64)
            ld=[k*(1+int(gates[0] in r)) for r in RAW]
            steps.append((vector(0),vector(1),out,*ld,one if t else zero,len(group)*len(gates)))
    def launch():
        for left,right,out,la,lb,beta,n in steps:
            cublas.sgemmBatched(handle,0,0,k,k,k,one.ctypes.data,right.data.ptr,lb,
                                left.data.ptr,la,beta.ctypes.data,out.data.ptr,k,n)
    return launch


def compare(cp, q,k,seed,groups,a,b,c,ref,norm,direct,name):
    import numpy as np
    side=k//2 if name=="two" else k
    g=49 if name=="two" else 7
    t=5 if name=="views" else g
    x,y=(cp.empty((len(data),t,side,side),dtype='f') for data in (a,b))
    z=cp.empty((len(c),g,side,side),dtype='f')
    run_gemm = (view_batch(cp,a,b,x,y,z,groups,k) if name=="views"
                else bsr.pointers(cp,(x,y,z),groups,side,g))
    code=source(k,name)
    mod=cp.RawModule(code=code)
    pre,post=(mod.get_function(key) for key in ("prepare","recover"))
    kk=np.int32(k)
    def candidate():
        pre((side*side//256,len(a)),(256,),(a,b,x,y,kk))
        run_gemm()
        post((side*side//256,len(c)),(256,),(z,c,kk))
    methods=dict(direct=direct,signed=candidate)
    def validate():
        errors={}
        for key,fn in methods.items():
            c.fill(cp.nan)
            fn()
            errors[key]=bsr.error(cp,c,ref,norm)
        return errors
    checks=validate()
    for fn in methods.values():
        fn()
    cp.cuda.Stream.null.synchronize()
    order=bsr.orders(seed)
    start,end=cp.cuda.Event(),cp.cuda.Event()
    start.record()
    end.record()
    end.synchronize()
    gpu,wall=({m:[] for m in methods} for _ in range(2))
    for pair in order:
        for label in pair:
            t0=perf_counter()
            start.record()
            methods[label]()
            end.record()
            end.synchronize()
            wall[label].append(1e3*(perf_counter()-t0))
            gpu[label].append(cp.cuda.get_elapsed_time(start,end))
    replay=validate()
    assert checks==replay
    return dict(method=name,order=order,errors=checks,replay=replay,gpu_ms=gpu,wall_ms=wall,
                workspace=x.nbytes+y.nbytes+z.nbytes,code=sha256(code.encode()).hexdigest())


def measure(cp,q,k,seed,names):
    data=bsr.counts(q,k)
    needed=data["stored_bytes"]+6*q*(2*k)**2*4+(1.75 if "two" in names else 1)*data["signed_workspace_bytes"]+5*bsr.GIB
    if cp.cuda.runtime.memGetInfo()[0]<needed:
        raise MemoryError(f"Need {needed/bsr.GIB:.2f} GiB free for validation")
    left,right,dest,groups=bsr.geometry(q,seed)
    rng=cp.random.RandomState(seed)
    a,b=(rng.standard_normal((len(keys),2*k,2*k),dtype='f') for keys in (left,right))
    c=cp.empty((len(dest),2*k,2*k),dtype='f')
    inputs=[bsr.digest(a),bsr.digest(b)]
    direct=bsr.pointers(cp,(a,b,c),groups,2*k,1)
    ref,norm=bsr.reference(cp,a,b,c,groups)
    results=[]
    for name in names:
        cp.get_default_memory_pool().free_all_blocks()
        row=compare(cp,q,k,seed,groups,a,b,c,ref,norm,direct,name)
        results.append(row)
        print(k,seed,name,summary([row],"gpu_ms"),flush=True)
    return dict(k=k,q=q,seed=seed,inputs=inputs,entries=int(c.size),results=results)


def summary(rows,clock):
    pairs=[(d,s) for r in rows for d,s in zip(r[clock]['direct'],r[clock]['signed'],strict=True)]
    assert len(pairs)==8*len(rows) and all(0<x<math.inf for pair in pairs for x in pair)
    return [round(median(x),4) for x in zip(*pairs)]+[round(median(100*(1-s/d) for d,s in pairs),4),
                                                     sum(s<d for d,s in pairs)]


def sources():
    return {file.name:sha256(file.read_bytes()).hexdigest() for file in
            (Path(__file__),HERE/"bsr_cuda.py",Path(sys.modules["structured_cubes"].__file__))}


def audit(data):
    assert data["sources"]==sources() and not data["tf32"]
    for case in data["cases"]:
        k,q,seed=case["k"],case["q"],case["seed"]
        assert case["entries"]==12*q*k*k and len(set(case["inputs"]))==2
        for row in case["results"]:
            assert row["order"]==bsr.orders(seed) and row["errors"]==row["replay"]
            assert all(0<=r[0]<2e-4 for r in row["errors"].values())
            assert row["code"]==sha256(source(k,row["method"]).encode()).hexdigest()
    for k in sorted({c['k'] for c in data['cases']}):
        for label in data['methods']:
            group=[r for c in data['cases'] if c["k"]==k for r in c["results"] if r['method']==label]
            print(2*k,label,*(summary(group,key) for key in ("gpu_ms","wall_ms")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths",type=int,nargs="+",default=[1024,1280,1536])
    parser.add_argument("--seeds",type=int,nargs="+",default=bsr.SEEDS)
    parser.add_argument("--methods",choices=VARIANTS,nargs="+",default=VARIANTS)
    cmd=parser.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--output",type=Path)
    cmd.add_argument("--audit",type=Path)
    args=parser.parse_args()
    if not __debug__ or (args.output and args.output.exists()) or any(k%32 or k<=0 for k in args.widths):
        parser.error("Enable assertions, use new output names and positive multiples of 32")
    if args.output:
        import cupy as cp
        dev=cp.cuda.runtime
        data=dict(sources=sources(),card=bsr.os.environ.get("CUDA_VISIBLE_DEVICES"),tf32=False,
                  gpu=dev.getDeviceProperties(0)["name"].decode(),cupy=cp.__version__,
                  runtime=dev.runtimeGetVersion(),driver=dev.driverGetVersion(),methods=args.methods,cases=[])
        for k in args.widths:
            for i,seed in enumerate(args.seeds):
                names=args.methods[::-1] if i%2 else args.methods
                data["cases"].append(measure(cp,16,k,seed,names))
                cp.get_default_memory_pool().free_all_blocks()
        with args.output.open("x") as out:
            json.dump(data,out,indent=2,allow_nan=False)
            out.write("\n")
    else:
        data=json.loads(args.audit.read_bytes())
    audit(data)
