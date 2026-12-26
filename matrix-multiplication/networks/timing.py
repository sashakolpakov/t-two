"""Common GPU timing protocol. Use a single process on an otherwise idle GPU."""
import os
os.environ.update(NVIDIA_TF32_OVERRIDE='0', CUPY_TF32='0', OPENBLAS_NUM_THREADS='1',
                  OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
from hashlib import sha256
from pathlib import Path
from statistics import median
import json
import time
import numpy as np
import cupy as cp

HERE = Path(__file__).resolve().parent
GIB = 1 << 30


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def guard(gib):
    free, total = cp.cuda.runtime.memGetInfo()
    if free < (gib+3)*GIB:
        raise MemoryError(f'{free/GIB:.1f} GiB free, need {gib+3}')
    cp.get_default_memory_pool().set_limit(size=gib*GIB)
    prop = cp.cuda.runtime.getDeviceProperties(0)
    return dict(device=prop['name'].decode(), gpu=os.getenv('CUDA_VISIBLE_DEVICES',''),
                driver=cp.cuda.runtime.driverGetVersion(), runtime=cp.cuda.runtime.runtimeGetVersion(),
                cublas=cp.cuda.cublas.getVersion(cp.cuda.device.get_cublas_handle()),
                free_start=free, limit_gib=gib, cupy=cp.__version__, numpy=np.__version__, tf32=False)


def generate(a,b,seed,kind):
    rng=np.random.default_rng(seed)
    n=len(a)
    hashes={}
    for name,x in [('a',a),('b',b)]:
        h=sha256()
        for i in range(0,n,128):
            shape=(min(n-i,128),n)
            if kind=='integer':
                panel=rng.integers(-1,2,size=shape,dtype='i4').astype('f4')
            else:
                panel=rng.standard_normal(shape,dtype='f4')
                if kind=='offset':
                    panel+=np.float32(1)
                elif kind=='opposed':
                    if name=='a':
                        panel[:,:n//2]*=16
                        panel[:,n//2:]/=16
                    elif i+len(panel)<=n//2:
                        panel/=16
                    elif i>=n//2:
                        panel*=16
                    else:
                        panel[:n//2-i]/=16
                        panel[n//2-i:]*=16
                elif kind!='normal':
                    raise ValueError(kind)
            x[i:i+len(panel)].set(panel)
            h.update(panel)
        hashes[name]=h.hexdigest()
    return hashes


def reference(a,b):
    n=len(a)
    ref=cp.empty((n,n),dtype=cp.float64)
    right=b.astype('f8')
    for i in range(0,n,1024):
        cp.matmul(a[i:i+1024].astype('f8'),right,out=ref[i:i+1024])
    return ref


def check(out,ref,norm):
    diff2=0.
    maximum=0.
    for i in range(0,len(out),1024):
        err=ref[i:i+1024]-out[i:i+1024]
        diff2+=float(cp.linalg.norm(err))**2
        maximum=max(maximum,float(cp.max(cp.abs(err))))
    rel=diff2**.5/norm
    if not np.isfinite(rel):
        raise ArithmeticError('nonfinite output')
    return dict(relative=rel,max_abs=maximum)


def measure(methods,a,b,out,seed,kind,rounds,meta,output):
    if output.exists():
        raise FileExistsError(output)
    n=len(a)
    hashes=generate(a,b,seed,kind)
    ref=reference(a,b)
    norm=float(cp.linalg.norm(ref))
    print(n,seed,kind,hashes,flush=True)
    errors={}
    for name,run in methods.items():
        out.fill(cp.nan)
        run()
        errors[name]=check(out,ref,norm)
        print(name,errors[name],flush=True)
        run()
    cp.cuda.Stream.null.synchronize()
    rng=np.random.default_rng(seed+1729)
    names=list(methods)
    # Each method occupies each position once per complete group of rounds.
    order=[]
    while len(order)<rounds:
        p=list(map(str,rng.permutation(names)))
        rows=[p[i:]+p[:i] for i in range(len(p))]
        rng.shuffle(rows)
        order.extend(rows)
    order=order[:rounds]
    stamps={k:[] for k in names}
    wall={k:[] for k in names}
    begin,end=cp.cuda.Event(),cp.cuda.Event()
    for row in order:
        for name in row:
            t=time.perf_counter()
            begin.record()
            methods[name]()
            end.record()
            end.synchronize()
            wall[name].append((time.perf_counter()-t)*1000)
            stamps[name].append(cp.cuda.get_elapsed_time(begin,end))
        print({k:round(v[-1],3) for k,v in stamps.items()},flush=True)
    for name,run in methods.items():
        out.fill(cp.nan)
        run()
        if check(out,ref,norm)!=errors[name]:
            raise ArithmeticError(('changed replay',name))
    print('medians',{k:median(v) for k,v in stamps.items()},flush=True)
    data=dict(meta,n=n,seed=seed,kind=kind,hashes=hashes,errors=errors,order=order,
              pool_bytes=cp.get_default_memory_pool().total_bytes(),norm=norm,
              gpu_ms=stamps,wall_ms=wall,common=digest(HERE/'timing.py'))
    with output.open('x') as f:
        json.dump(data,f,indent=2,sort_keys=True,allow_nan=False)
        f.write('\n')
