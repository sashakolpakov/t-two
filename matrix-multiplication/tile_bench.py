"""Compare one and two outer seven-product tensors on native MPS leaves."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

import stream_gemm as sg
import tile_maps as tm
import vendor_gemm as vg

HERE = sg.HERE
SOURCES = ("tile_bench.py","tile_maps.py","native_runner.mm","vendor_gemm.metal",
           "vendor_gemm.py","stream_gemm.py")
COORDS = ("basis","gauss")
LABELS = tuple(f"{kind}_{c}" for kind in ("mps","serial","one","two") for c in COORDS)


def orders(seed,cycles):
    rng = Random(seed)
    result = []
    for _ in range(cycles):
        names = list(LABELS)
        rng.shuffle(names)
        block = [[names[(i+j)%8] for i in (0,1,-1,2,-2,3,-3,4)] for j in range(8)]
        rng.shuffle(block)
        result.extend(block)
    for col in zip(*result):
        assert Counter(col)==Counter({k:cycles for k in LABELS})
    adjacent = Counter((x,y) for row in result for x,y in zip(row,row[1:]))
    assert len(adjacent)==56 and set(adjacent.values())=={cycles}
    return result


def specification(n,seed,cycles):
    assert n%4==0
    count = n*n
    space = 4*49*(n//4)**2
    buffers = dict(a="a",b="b",out=8*count,x=space,y=space,z=space)
    methods,stats = {},{}
    text = {"vendor.metal":(HERE/"vendor_gemm.metal").read_text()}

    def kernel(file,name,threads,keys,params):
        return dict(name=name,source=file,threads=threads,buffers=keys.split(),params=params)

    def gemm(m,batch):
        return dict(gemm=[m,m,m,batch],buffers=["x","y","z"])

    for g,c in enumerate(COORDS):
        p = [count,g]
        methods["mps_"+c] = [kernel("vendor.metal","encode",count,"a b x y",p),gemm(n,3),
                             kernel("vendor.metal","decode",count,"z out",p)]
        stats["mps_"+c] = dict(leaf=n,products=3*n**3,linear=(5 if g else 13)*count,
                              active_bytes=60*count)
    for d,name in enumerate(("serial","one","two")):
        m = n>>d
        path = f"d{d}.metal"
        text[path],gates = tm.source(n,d)
        coeffs = tm.verify_maps(d)
        for g,c in enumerate(COORDS):
            key = name+"_"+c
            stages = methods[key] = []
            for s in range(3):
                p = [s,g]
                stages += [kernel(path,"pack_inputs",m*m,"a b x y",p),gemm(m,7**d),
                           kernel(path,"unpack_output",m*m,"z out",p)]
            stats[key] = dict(leaf=m,products=3*7**d*m**3,linear=3*gates*m*m+(5 if g else 17)*count,
                              gates=gates,coefficients=coeffs,active_bytes=24*count+12*7**d*m*m)
    for row in stats.values():
        row["total"] = 2*row["products"]-row["products"]//row["leaf"]+row["linear"]
    return dict(buffers=buffers,methods=methods,order=orders(seed,cycles),warmups=1),text,stats


def summarize(data):
    clocks = {}
    for key in ("samples_ms","submit_ms"):
        raw = data[key]
        assert set(raw)==set(LABELS)
        assert all(len(v)==len(data["order"]) and all(math.isfinite(x) and x>0 for x in v)
                   for v in raw.values())
        med = {k:median(v) for k,v in raw.items()}
        best = min(LABELS[:4],key=med.get)
        clocks[key] = dict(median_ms=med,fastest_direct=best)
        for name in LABELS[4:]:
            pairs = [1-x/y for x,y in zip(raw[name],raw[best],strict=True)]
            clocks[key][name] = dict(time_saved=1-med[name]/med[best],
                                    median_paired_saving=median(pairs),wins=sum(x>0 for x in pairs))
    return clocks


def digest(text):
    return sha256(text.encode()).hexdigest()


def pressure():
    if subprocess.check_output(["sysctl","-n","kern.memorystatus_vm_pressure_level"]).strip()!=b"1":
        raise RuntimeError("memory pressure elevated")


def run(root,n,seed,cycles):
    plan,text,stats = specification(n,seed,cycles)
    size = 16*n*n+sum(x for x in plan["buffers"].values() if isinstance(x,int))
    print(n,"shared MiB",size/2**20,"rounds",len(plan["order"]),flush=True)
    if size>1250*2**20:
        raise RuntimeError("memory budget")
    pressure()
    sg.operands(root,n,seed)
    inputs = {x:sg.digest(root/x) for x in ("a","b")}
    previous = HERE/f"vendor-{n}.json"
    if previous.exists() and seed==241220+n:
        comp = json.loads(previous.read_text())
        assert all(comp["inputs"][x]==inputs[x] for x in inputs)
    for path,src in text.items():
        (root/path).write_text(src)
    (root/"plan.json").write_text(json.dumps(plan,sort_keys=True))
    pressure()
    start = datetime.now(timezone.utc).isoformat()
    subprocess.run([str(root/"driver")],cwd=root,check=True)
    end = datetime.now(timezone.utc).isoformat()
    data = json.loads((root/"results.json").read_bytes())
    assert sum(data["buffer_bytes"].values())==size
    assert data.pop("methods")==plan["methods"]
    assert data["order"]==plan["order"] and data["warmups"]==plan["warmups"]
    assert not data["mps_allow_reduced_precision"] and not data["metal_fast_math"]
    data["summary"] = summarize(data)
    print(n,"GPU",data["summary"]["samples_ms"],flush=True)
    pressure()
    errors = sg.verify(root,n,LABELS)
    data.update(inputs=inputs,shaders={p:digest(s) for p,s in text.items()},stats=stats,
                plan_sha256=sg.digest(root/"plan.json"),n=n,seed=seed,limit=sg.LIMIT,
                cycles=cycles,errors=errors,start=start,end=end)
    print(n,"relative Frobenius", {k:v["relative_frobenius"] for k,v in errors.items()},flush=True)
    return data


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--size",type=int,required=True)
    ap.add_argument("--cycles",type=int,default=1)
    ap.add_argument("--seed",type=int,default=241220)
    ap.add_argument("--output",type=Path,required=True)
    args = ap.parse_args()
    if not __debug__ or args.output.exists() or args.cycles<1 or args.size%128 or args.size<128:
        ap.error("enable assertions, use new path, positive cycles and side a multiple of 128")
    hashes = {name:sg.digest(HERE/name) for name in SOURCES}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(vg.BUILD+["-o",str(root/"driver")],cwd=HERE,check=True)
        data = run(root,args.size,args.size+args.seed,args.cycles)
        assert hashes=={name:sg.digest(HERE/name) for name in SOURCES}
        data.update(sources=hashes,build=vg.BUILD,numpy=sg.np.__version__,
                    scope="GPU-resident Cartesian complex64 AB including all packing and unpacking")
        with args.output.open("x") as f:
            json.dump(data,f,allow_nan=False,sort_keys=True,indent=2)
            f.write("\n")
    if not all(e["passed"] for e in data["errors"].values()):
        raise ArithmeticError("accuracy failure, results preserved")


if __name__=="__main__":
    main()
