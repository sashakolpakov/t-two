"""Pack the left signed operand in transposed order inside the existing fused maps."""
import re,sys,json,argparse
from pathlib import Path
from unittest.mock import patch
from hashlib import sha256
from datetime import datetime,timezone
import compare
import vertex
import variants
import bsr_cuda as bsr
from structured_cubes import STRASSEN
HERE=Path(__file__).resolve().parent


def source(w,depth):
    width=w//(1<<depth)
    k=w//2
    if depth==2:
        code=variants.source(k,"two")
        pre,post=code.split('extern "C" __global__ void recover')
        orig=pre[pre.index("\n{\n")+1:]
    else:
        orig=""
        for slot,(name,dst) in enumerate((("a","x"),("b","y"))):
            vals=[f"{name}[p+{t//2*w*k+t%2*k}]" for t in range(4)]
            for g in range(7):
                orig+=f"{dst}[u*7+i+{g*k*k}]={variants.expr(vals,STRASSEN[g][slot])};\n"
        orig+="}\n"
        post=bsr.KERNEL.split('extern "C" __global__ void recover')[1]
    reads=sorted(set(re.findall(r"a\[p\+(\d+)\]",orig)))
    assert len(reads)==4**depth
    pre=f'''extern "C" __global__ void prepare(const float* __restrict__ a,const float* __restrict__ b,
          float* __restrict__ x,float* __restrict__ y,int unused){{
    int r=blockIdx.x/({width}/16)*16,c=blockIdx.x%({width}/16)*16;
    int u0=threadIdx.x/16,v0=threadIdx.x%16;
    int i=(r+u0)*{width}+c+v0;
    int p=blockIdx.y*{w*w}+(r+u0)*{w}+c+v0;
    int q=blockIdx.y*{w*w}+(c+u0)*{w}+r+v0;
    int u=blockIdx.y*{width**2};
    __shared__ float tile[{len(reads)}][16][17];
'''
    for j,addr in enumerate(reads):
        pre+=f"tile[{j}][u0][v0]=a[q+{addr}];\n"
        orig=orig.replace(f"a[p+{addr}]",f"tile[{j}][v0][u0]")
    return pre+"\n__syncthreads();\n"+orig+'\nextern "C" __global__ void recover'+post


def batched(cp,x,y,z,groups,width,gates):
    import numpy as np
    from cupy.cuda import cublas
    handle=cp.cuda.device.get_cublas_handle()
    one,zero=np.array(1,'f'),np.array(0,'f')
    calls=[]
    for phase,group in enumerate(groups):
        def addresses(arr,m):
            return cp.asarray([arr.data.ptr+(gates*item[m]+g)*width*width*4
                               for item in group for g in range(gates)],dtype=cp.uint64)
        xx,yy,zz=[addresses(t,slot) for slot,t in enumerate((x,y,z))]
        calls.append((xx,yy,zz,one if phase else zero,len(group)*gates))
    def run():
        for xx,yy,zz,beta,count in calls:
            cublas.sgemmBatched(handle,0,1,width,width,width,one.ctypes.data,yy.data.ptr,width,
                                xx.data.ptr,width,beta.ctypes.data,zz.data.ptr,width,count)
    return run


def build(cp,a,b,c,seed,depth):
    import numpy as np
    w=a.shape[1]
    width=w//(1<<depth)
    gates=7**depth
    x,y,z=[cp.empty((len(t),gates,width,width),dtype='f') for t in (a,b,c)]
    module=cp.RawModule(code=source(w,depth))
    pre,post=[module.get_function(m) for m in ("prepare","recover")]
    kk=np.int32(w//2)
    mult=batched(cp,x,y,z,bsr.geometry(16,seed)[3],width,gates)
    def run():
        pre((width*width//256,len(a)),(256,),(a,b,x,y,kk))
        mult()
        post((width*width//256,len(c)),(256,),(z,c,kk))
    return run, x.nbytes+y.nbytes+z.nbytes


def pins():
    return compare.pins() | {p.name:sha256(p.read_bytes()).hexdigest() for p in
           (Path(__file__), Path(variants.__file__), Path(sys.modules["structured_cubes"].__file__))}


def run():
    import cupy as cp
    import numpy as np
    rt=cp.cuda.runtime
    data=dict(sources=pins(),card=bsr.os.getenv("CUDA_VISIBLE_DEVICES"),tf32=False,
              gpu=rt.getDeviceProperties(0)["name"].decode(),cupy=cp.__version__,numpy=np.__version__,
              runtime=rt.runtimeGetVersion(),driver=rt.driverGetVersion(),
              cublas=cp.cuda.cublas.getVersion(cp.cuda.device.get_cublas_handle()),
              start=datetime.now(timezone.utc).isoformat(),cases=[])
    with patch.object(vertex,"build",build):
        for w in [1024,2048]:
            for seed in bsr.SEEDS:
                rows=compare.run(cp,seed,w,["t1","t2"] if seed==bsr.SEEDS[0] else ["t2","t1"])
                for r in rows:
                    r["code"]=sha256(source(w,int(r["method"][1])).encode()).hexdigest()
                    data["cases"].append(r)
                cp.get_default_memory_pool().free_all_blocks()
    data["end"]=datetime.now(timezone.utc).isoformat()
    return data


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    assert __debug__ and not args.output.exists()
    data=run()
    with args.output.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")
