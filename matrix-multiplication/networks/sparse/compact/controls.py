"""Match the grouped Lt dispatch with a six-call direct algorithm on the permuted cycle."""
from pathlib import Path
from datetime import datetime,timezone
from hashlib import sha256
from unittest.mock import patch
import argparse,os,json
import cyclic,tuned,compare,vertex
import bsr_cuda as bsr

HERE=Path(__file__).resolve().parent
DIRECT=r'''
extern "C" __global__ void pack(const float * __restrict__ a, const float * __restrict__ b,
             float * __restrict__ x, float * __restrict__ y, const int *perm) {
    int r=(blockIdx.x/(W/16))*16,s=(blockIdx.x%(W/16))*16;
    int u=threadIdx.x/16,v=threadIdx.x%16;
    int i=(r+u)*W+s+v,h=blockIdx.y;
    y[h*D+i]=b[perm[32+h]*D+i];
#if TRANSPOSE
    __shared__ float tile[16][17];
    tile[u][v]=a[perm[h]*D+(s+u)*W+r+v];
    __syncthreads();
    x[h*D+i]=tile[v][u];
#else
    x[h*D+i]=a[perm[h]*D+i];
#endif
}
extern "C" __global__ void restore(const float * __restrict__ z,float * __restrict__ c,const int *perm) {
    int i=blockIdx.x*blockDim.x+threadIdx.x,h=blockIdx.y;
    c[perm[64+h]*D+i]=z[h*D+i];
}
'''


def source(w,t):
    return f"#define W {w}\n#define D {w*w}\n#define TRANSPOSE {int(t)}\n"+DIRECT


def pins():
    return cyclic.pins()|{"controls.py":sha256(Path(__file__).read_bytes()).hexdigest()}


def trial(cp,w,seed,control,methods):
    t=control.endswith("1")
    free=control.startswith("free")
    perm=cyclic.layout(seed)
    table=cp.asarray(perm,dtype="i")
    order=cp.asarray([perm[64:].index(j) for j in range(48)],dtype="i")
    last_direct=False
    original=bsr.error
    def direct(cp,arrays,groups,width,gates):
        assert width==w and gates==1
        a,b,c=arrays
        x,y=cp.empty_like(a),cp.empty_like(b)
        z=c if free else cp.empty_like(c)
        module=cp.RawModule(code=source(w,t))
        pre,post=[module.get_function(n) for n in ("pack","restore")]
        gemm=cyclic.mult(cp,x,y,z,w,1,t)
        def prepare():
            pre((w*w//256,32),(256,),(a,b,x,y,table))
        if free:
            prepare()
        def body():
            keep=x,y,z
            if not free:
                prepare()
            gemm()
            if not free:
                post((w*w//256,48),(256,),(z,c,table))
        timed=tuned.capture(cp,body)
        def launch():
            nonlocal last_direct
            last_direct=True
            timed()
        return launch

    def error(cp,c,ref,norm):
        nonlocal last_direct
        # The sensitivity control ends in cyclic order. Restore that order
        # solely for the untimed FP64 comparison. Signed always restores it.
        matrix=c[order] if last_direct and free else c
        last_direct=False
        return original(cp,matrix,ref,norm)

    with (patch.object(vertex,"build",cyclic.build),patch.object(bsr,"pointers",direct),
          patch.object(bsr,"error",error)):
        rows=compare.run(cp,seed,w,methods)
    for r in rows:
        d=int(r["method"][1:])
        r.update(code=sha256(cyclic.code(w,d%10,d>=10).encode()).hexdigest(),
                 control=control,direct_code=sha256(source(w,t).encode()).hexdigest(),
                 direct_extra_bytes=(64 if free else 112)*w*w*4)
    return rows


def run(controls,widths,methods):
    from screen import cp,np,call
    rt=cp.cuda.runtime
    data=dict(sources=pins(),card=os.getenv("CUDA_VISIBLE_DEVICES"),tf32=False,
              gpu=rt.getDeviceProperties(0)["name"].decode(),cupy=cp.__version__,numpy=np.__version__,
              runtime=rt.runtimeGetVersion(),driver=rt.driverGetVersion(),controls=controls,
              cublas=cp.cuda.cublas.getVersion(cp.cuda.device.get_cublas_handle()),
              config=tuned.CONFIG,start=datetime.now(timezone.utc).isoformat(),cases=[])
    for ctl in controls:
        print(ctl,flush=True)
        for w in widths:
            for seed in bsr.SEEDS:
                rows=trial(cp,w,seed,ctl,methods if seed==bsr.SEEDS[0] else methods[::-1])
                data["cases"].extend(rows)
                cp.cuda.Stream.null.synchronize()
                for cfg in tuned.configs:
                    cfg.close()
                    call("Destroy",cfg.handle)
                tuned.configs.clear()
                cp.get_default_memory_pool().free_all_blocks()
    data["end"]=datetime.now(timezone.utc).isoformat()
    return data


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--controls",nargs="+",default=["paid0","paid1","free0","free1"])
    parser.add_argument("--widths",nargs="+",type=int,default=[2048])
    parser.add_argument("--methods",nargs="+",default=["c11"])
    args=parser.parse_args()
    assert __debug__ and not args.output.exists()
    data=run(args.controls,args.widths,args.methods)
    with args.output.open("x") as handle:
        json.dump(data,handle,indent=2,allow_nan=False)
        handle.write("\n")
