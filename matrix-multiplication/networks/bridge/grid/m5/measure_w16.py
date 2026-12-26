"""Dense W16, m=3, 4x4 leaves against direct MPS, paired like main-1-direct.json."""
import argparse
from datetime import datetime, timezone
import gc
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
import audit_grid as ag
sys.path.insert(0,str(HERE.parents[1]/"metal"))
import plans as p

N = 2048
SHADER = HERE/"weighted.metal"


def pins():
    files = [Path(__file__),SHADER,Path(p.__file__),Path(p.__file__).with_name("measure.py"),
             p.MM/"deferred_validation.py",p.MM/"native_runner.mm"]
    return ag.pins("direct") | {str(f.relative_to(p.MM)):p.digest(f.read_bytes()) for f in files} | {
        "compiled.mm":p.digest(p.deferred_validation.driver_source().encode())}


def serialize(root):
    """Flatten the exact signed indices and FP32 scales into one read-only table."""
    import numpy as np
    import stream
    grid = stream.plan(16)
    bill=ag.counts(1,16,4)
    assert grid["Q"] == 512 and grid["R"] == bill["weighted"]["gates_per_path"]
    assert grid["maps"] == [bill[k] for k in ("alpha","beta","gamma")]
    layers=grid["layers"]
    banks=[layers[0][-1].rows,layers[1][-1].rows,layers[2][0].n]
    slab=max(len(v[0]) for v in grid["slabs"])
    peak=max([512**2]+[s.rows for layer in layers for s in layer[:-1]])
    sizes={"a":4*N*N,"b":4*N*N,"out":4*N*N,
           "p0":64*peak,"p1":64*peak,"x":64*slab,"y":64*slab,"z":64*slab}
    sizes.update({key:64*n for key,n in zip("ABC",banks,strict=True)})
    calls=[]
    digest=sha256()
    with (root/"table").open("wb") as table:
        def upload(v):
            if v is None:
                return 0
            start=table.tell()//4
            buf=np.ascontiguousarray(v,dtype="f4" if v.dtype.kind=="f" else "i4")
            digest.update(buf)
            table.write(buf)
            return start

        def emit(name, tiles, x, y, *params):
            calls.append(dict(name=name,source=SHADER.name,buffers=[x,y,"table"],
                              params=list(map(int,params)),threads=int(tiles)*16))

        def apply(stage,x,y,offset=0):
            assert sizes[x]>=stage.n*64 and sizes[y]>=(offset+stage.rows)*64
            emit("linear_map",stage.rows,x,y,upload(stage.ptr),upload(stage.col),
                 upload(stage.scale),offset)

        for j,key in enumerate("ab"):
            emit("reorder",512**2,key,"p0",upload(grid["coords"][j]),0)
            source="p0"
            for i,stage in enumerate(layers[j]):
                target=key.upper() if i==len(layers[j])-1 else f"p{(i+1)%2}"
                apply(stage,source,target)
                source=target
        end=0
        for left,right,offset,adj in grid["slabs"]:
            count=len(left)
            assert len(right)==count==adj.n and offset==end
            end+=adj.rows
            emit("join_pair",count,"A","x",upload(left))
            emit("join_pair",count,"B","y",upload(right))
            calls.append(dict(name="tile_product",source=SHADER.name,buffers=["x","y","z"],
                              threads=count*16))
            apply(adj,"z","C",offset)
        assert end==banks[2]
        source="C"
        for i,stage in enumerate(layers[2]):
            target=f"p{i%2}"
            apply(stage,source,target)
            source=target
        emit("reorder",512**2,source,"out",upload(grid["coords"][2]),1)
        sizes["table"]=table.tell()
    return dict(plan=dict(buffers=sizes|{"a":"a","b":"b","table":"table"},warmups=2,
                          methods=dict(direct=[dict(gemm=[N,N,N,1],buffers=["a","b","out"])],
                                       weighted=calls)),
                sizes=sizes,table_sha256=digest.hexdigest(),slabs=len(grid["slabs"]))


def timed(root,meta,seed):
    import measure
    plan=meta["plan"]|{"order":ag.orders(seed,"direct",4)}
    raw=p.payload(plan)
    (root/"plan.json").write_bytes(raw)
    hashes=measure.inputs(root,1,N,seed)
    free=measure.guard(root,sum(meta["sizes"].values()))
    subprocess.run([root/"driver"],check=True,cwd=root)
    native=json.loads((root/"results.json").read_bytes())
    assert native.pop("methods")==plan["methods"]
    errors=measure.verify(root,1,N,seed,native["warmup_hashes"])
    for m in errors:
        (root/(m+".bin")).unlink()
    return dict(seed=seed,inputs=hashes,entries=N*N,errors=errors,plan_sha256=p.digest(raw),
                free_pct_before=free,workspace_bytes=dict(direct=0,weighted=sum(meta["sizes"].values())-12*N*N),
                order=native.pop("order"),gpu_ms=native.pop("samples_ms"),
                wall_ms=native.pop("submit_ms"),native=native)


def measure_all(output):
    import numpy as np
    import measure
    data=dict(start=datetime.now(timezone.utc).isoformat(),q=1,t=16,leaf=4,control="direct",
              rounds=4,seeds=list(p.SEEDS),counts=ag.counts(1,16,4),source_sha256=pins(),
              numpy=np.__version__,tolerance=p.LIMIT,cases=[],build=p.BUILD)
    with TemporaryDirectory(dir=HERE) as d:
        root=Path(d)
        measure.guard(root,2112*p.MIB)
        start=perf_counter()
        meta=serialize(root)
        data["prepare_ms"]=1000*(perf_counter()-start)
        data.update({k:v for k,v in meta.items() if k!="plan"})
        print("Plan",data["prepare_ms"],data["slabs"],sum(meta["sizes"].values()),flush=True)
        gc.collect()
        (root/SHADER.name).write_bytes(SHADER.read_bytes())
        (root/"native.mm").write_text(p.deferred_validation.driver_source())
        subprocess.run(p.BUILD,cwd=root,check=True)
        for seed in p.SEEDS:
            row=timed(root,meta,seed)
            data["cases"].append(row)
            print(seed,row["errors"],row["gpu_ms"],flush=True)
    data.update(end=datetime.now(timezone.utc).isoformat(),summary=ag.summarize(data))
    with output.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")
    print(data["summary"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if not __debug__ or args.output.exists():
        parser.error("Enable assertions and supply a new path")
    measure_all(args.output)
