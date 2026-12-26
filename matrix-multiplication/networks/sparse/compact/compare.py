"""Time independent two-method trials on exactly the original permuted-cycle inputs."""
from pathlib import Path
import argparse
from hashlib import sha256
import json
import math
import os
import sys
from time import perf_counter
from statistics import median
from datetime import datetime,timezone

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import bsr_cuda as bsr
import vertex


def pins():
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__),Path(bsr.__file__),Path(vertex.__file__))}


def run(cp,seed,w,methods):
    akeys,bkeys,ckeys,groups=bsr.geometry(16,seed)
    rng=cp.random.RandomState(seed)
    a,b=[rng.standard_normal((len(keys),w,w),dtype='f') for keys in (akeys,bkeys)]
    c=cp.empty((len(ckeys),w,w),dtype='f')
    direct=bsr.pointers(cp,(a,b,c),groups,w,1)
    inputs=[bsr.digest(t) for t in (a,b)]
    ref,norm=bsr.reference(cp,a,b,c,groups)
    rows=[]
    for method in methods:
        candidate,space=vertex.build(cp,a,b,c,seed,int(method[1:]))
        names=dict(direct=direct,signed=candidate)
        def validate():
            e={}
            for m,f in names.items():
                c.fill(cp.nan)
                f()
                e[m]=bsr.error(cp,c,ref,norm)
            return e
        errors=validate()
        for f in names.values(): f()
        order=bsr.orders(seed)
        gpu,wall=({m:[] for m in names} for _ in range(2))
        start,end=cp.cuda.Event(),cp.cuda.Event()
        start.record()
        end.record()
        end.synchronize()
        for pair in order:
            for m in pair:
                clock=perf_counter()
                start.record()
                names[m]()
                end.record()
                end.synchronize()
                wall[m].append(1000*(perf_counter()-clock))
                gpu[m].append(cp.cuda.get_elapsed_time(start,end))
        replay=validate()
        assert errors==replay
        row=dict(method=method,seed=seed,width=w,order=order,inputs=inputs,
                 gpu_ms=gpu,wall_ms=wall,errors=errors,replay=replay,workspace=space,
                 entries=int(c.size),code=sha256(vertex.source(w//2).encode()).hexdigest())
        print(seed,w,method,summary([row],"gpu_ms"),flush=True)
        rows.append(row)
        del candidate,names,f
    return rows


def summary(group,label):
    d,s=([t for r in group for t in r[label][key]] for key in bsr.METHODS)
    delta=[100*(1-b/a) for a,b in zip(d,s,strict=True)]
    return [round(median(row),4) for row in (d,s,delta)]+[sum(t>0 for t in delta)]


def check(data):
    assert pins()==data["sources"] and data["tf32"] is False
    rows=data["cases"]
    assert len(rows)==2*len(data["widths"])*len(data["methods"])
    for w in data["widths"]:
        for method in data["methods"]:
            chunk=[r for r in rows if r["width"]==w and r["method"]==method]
            assert [r["seed"] for r in chunk]==list(bsr.SEEDS)
            for r in chunk:
                vertex.indices(r["seed"])
                assert r["order"]==bsr.orders(r["seed"]) and r["errors"]==r["replay"]
                assert r["entries"]==48*w*w and r["workspace"]==16*12*w*w*4
                assert r["code"]==sha256(vertex.source(w//2).encode()).hexdigest()
                for e in r["errors"].values():
                    assert 0<=e[0]<2e-4 and math.isfinite(e[1])
                for clock in ("gpu_ms","wall_ms"):
                    assert all(len(arr)==8 and all(0<x<math.inf for x in arr) for arr in r[clock].values())
            print(w,method,summary(chunk,"gpu_ms"),summary(chunk,"wall_ms"),
                  max(r["errors"]["signed"][0] for r in chunk))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output",type=Path)
    mode.add_argument("--check",type=Path)
    parser.add_argument("--widths",type=int,nargs="+",choices=(1024,2048),default=[1024,2048])
    parser.add_argument("--methods",nargs="+",choices=("v16","v8","v4","v2","v1"),default=["v16","v4","v2"])
    args=parser.parse_args()
    assert __debug__ and (not args.output or not args.output.exists())
    if args.output:
        import cupy as cp
        import numpy as np
        runtime=cp.cuda.runtime
        data=dict(sources=pins(),gpu=runtime.getDeviceProperties(0)["name"].decode(),
                  cupy=cp.__version__,numpy=np.__version__,driver=runtime.driverGetVersion(),
                  cublas=cp.cuda.cublas.getVersion(cp.cuda.device.get_cublas_handle()),
                  card=os.getenv("CUDA_VISIBLE_DEVICES"),runtime=runtime.runtimeGetVersion(),
                  start=datetime.now(timezone.utc).isoformat(),tf32=False,cases=[],
                  widths=args.widths,methods=args.methods)
        for w in args.widths:
            for seed in bsr.SEEDS:
                methods=args.methods if seed==bsr.SEEDS[0] else args.methods[::-1]
                data["cases"].extend(run(cp,seed,w,methods))
                cp.get_default_memory_pool().free_all_blocks()
        data["end"]=datetime.now(timezone.utc).isoformat()
        with args.output.open("x") as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write("\n")
    else:
        data=json.loads(args.check.read_bytes())
    check(data)
