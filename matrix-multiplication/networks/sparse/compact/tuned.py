"""Test cuBLASLt algorithm 20 on each path of the same packed block-sparse product."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
import compare,vertex,variants
import bsr_cuda as bsr
HERE=Path(__file__).resolve().parent
HELPERS=HERE.parent.parent/"leaf_tune"
if not HELPERS.is_dir():
    HELPERS=HERE/"ltpkg"
sys.path.insert(0,str(HELPERS))
CONFIG=(20,24,26,0,0)
OLD=bsr.pointers


def pins():
    return compare.pins() | {p.name:sha256(p.read_bytes()).hexdigest() for p in
        (Path(__file__),Path(variants.__file__),Path(sys.modules["structured_cubes"].__file__),HELPERS/"screen.py")}


def configure(batch,w):
    from screen import C,ptr,call,ref,Choices,Heuristic
    handle=ptr()
    call('Create',ref(handle))
    cfg=Choices(handle,batch,w,w)
    algo=(C.c_uint64*8)()
    call("MatmulAlgoInit",handle,68,0,0,0,0,0,CONFIG[0],ref(algo))
    for key,value in zip((1,6,4,5),CONFIG[1:]):
        call("MatmulAlgoConfigSetAttribute",ref(algo),key,ref(C.c_int32(value)),C.c_size_t(4))
    answer=Heuristic()
    call("MatmulAlgoCheck",handle,cfg.op,cfg.left,cfg.right,cfg.dest,cfg.dest,ref(algo),ref(answer))
    assert not answer.status and not answer.workspace
    cfg.options[0]=Heuristic(algo)
    return cfg


def capture(cp,fn):
    # Capture exactly the calls made by each candidate/control. Wait on both
    # sides of the graph so the original default-stream clock brackets it.
    fn()
    cp.cuda.Stream.null.synchronize()
    queue=cp.cuda.Stream(non_blocking=True)
    with queue:
        queue.begin_capture()
        fn()
        graph=queue.end_capture()
    def launch():
        keepalive=fn
        graph.launch(stream=cp.cuda.Stream.null)
    return launch


def lt(cp,arrays,groups,w,gates):
    from screen import C,ref,ptr,call
    cfg=configure(gates,w)
    configs.append(cfg)
    a,b,c=arrays
    commands=[]
    for t,group in enumerate(groups):
        for i,j,o in group:
            commands.append((cfg.handle,cfg.op,ref(C.c_float(1)),ptr(b[j].data.ptr),cfg.left,
                       ptr(a[i].data.ptr),cfg.right,ref(C.c_float(t)),ptr(c[o].data.ptr),cfg.dest,
                       ptr(c[o].data.ptr),cfg.dest,ref(cfg.options[0].algo),ptr(),C.c_size_t(0)))
    def launch():
        keepalive=arrays
        stream=ptr(cp.cuda.get_current_stream().ptr)
        for args in commands:
            call("Matmul",*args,stream)
    return launch


def build(cp,a,b,c,seed,depth):
    import numpy as np
    w=a.shape[1]
    width=w//(1<<depth)
    gates=7**depth
    x,y,z=[cp.empty((len(t),gates,width,width),dtype='f') for t in (a,b,c)]
    code=variants.source(w//2,"two" if depth==2 else "original")
    module=cp.RawModule(code=code)
    pre,post=[module.get_function(m) for m in ("prepare","recover")]
    kk=np.int32(w//2)
    mult=lt(cp,(x,y,z),bsr.geometry(16,seed)[3],width,gates)
    def run():
        pre((width*width//256,len(a)),(256,),(a,b,x,y,kk))
        mult()
        post((width*width//256,len(c)),(256,),(z,c,kk))
    return capture(cp,run),x.nbytes+y.nbytes+z.nbytes


def run(controls,widths):
    import cupy as cp
    import numpy as np
    from screen import call
    rt=cp.cuda.runtime
    data=dict(sources=pins(),card=os.getenv("CUDA_VISIBLE_DEVICES"),tf32=False,
              gpu=rt.getDeviceProperties(0)["name"].decode(),cupy=cp.__version__,numpy=np.__version__,
              runtime=rt.runtimeGetVersion(),driver=rt.driverGetVersion(),
              cublas=cp.cuda.cublas.getVersion(cp.cuda.device.get_cublas_handle()),
              config=CONFIG,controls=controls,widths=widths,start=datetime.now(timezone.utc).isoformat(),cases=[])
    for control in controls:
        print(control,flush=True)
        def direct(cp,*args):
            return capture(cp,lt(cp,*args)) if control=="lt" else OLD(cp,*args)
        with patch.object(vertex,"build",build),patch.object(bsr,"pointers",direct):
            for w in widths:
                for seed in bsr.SEEDS:
                    rows=compare.run(cp,seed,w,["l1","l2"] if seed==bsr.SEEDS[0] else ["l2","l1"])
                    for r in rows:
                        code=variants.source(w//2,"two" if r["method"]=="l2" else "original")
                        r["code"]=sha256(code.encode()).hexdigest()
                        r["control"]=control
                        data["cases"].append(r)
                    cp.cuda.Stream.null.synchronize()
                    for cfg in configs:
                        cfg.close()
                        call("Destroy",cfg.handle)
                    configs.clear()
                    cp.get_default_memory_pool().free_all_blocks()
    data["end"]=datetime.now(timezone.utc).isoformat()
    return data


configs=[]
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--controls",nargs="+",choices=["batch","lt"],default=["batch","lt"])
    parser.add_argument("--widths",nargs="+",type=int,choices=[1024,2048],default=[1024,2048])
    args=parser.parse_args()
    assert __debug__ and not args.output.exists()
    data=run(args.controls,args.widths)
    with args.output.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")
