"""One real MPS GEMM against seven streamed groups of MPS subproducts."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

import stream_gemm as sg
import tile_bench as tb
import tile_maps as tm
import vendor_gemm as vg

HERE = sg.HERE
LABELS = ("mps","one","two","three")
SOURCES = ("real_tiles.py","tile_bench.py","tile_maps.py","vendor_gemm.py","stream_gemm.py",
           "native_runner.mm")


def coeffs(slot):
    count = 7 if slot==2 else 4
    v = [tm.transform([int(i==j) for j in range(count)],1,slot) for i in range(count)]
    return v if slot==2 else list(zip(*v,strict=True))


def kernels(n,d):
    """Split the top digit to fit. Each inner map is evaluated in registers."""
    assert n%2**d==0 and 1<=d<=3
    e,m = d-1,n>>d
    side = n//2
    batch = 7**e
    lines = ["#include <metal_stdlib>","using namespace metal;"]
    local = f"    uint j=(i/{m}u)*{n}u+i%{m}u;"
    outer = [side*(r*n+c) for r in range(2) for c in range(2)]
    inner = [m*(r*n+c) for r,c in (tm.cell(k,e) for k in range(4**e))]
    forms = [coeffs(slot) for slot in range(3)]
    assert forms[2][0]==[1]*4
    assert all(x in (-1,0,1) for rows in forms for row in rows for x in row)
    ops = 0
    for g in range(7):
        lines.append(f"""kernel void pack_{g}(device const float *a,device const float *b,
                device float *x,device float *y,uint i [[thread_position_in_grid]]) {{""")
        lines.append(local)
        for slot,arg,dst in [(0,"a","x"),(1,"b","y")]:
            for k,offset in enumerate(inner):
                terms = [("+" if sign>0 else "-")+f"{arg}[j+{base+offset}u]"
                         for sign,base in zip(forms[slot][g],outer,strict=True) if sign]
                ops += len(terms)-1
                lines.append(f"    float {arg}{k}="+''.join(terms).lstrip('+')+";")
            start = len(lines)
            data = tm.transform([tm.Wire(f"{arg}{k}",lines) for k in range(4**e)],e,slot)
            ops += len(lines)-start
            for k,wire in enumerate(data):
                lines.append(f"    {dst}[i+{k*m*m}u]={wire.name};")
        lines.append("}")
        lines.append(f"""kernel void scatter_{g}(device const float *z,device float *out,
                    uint i [[thread_position_in_grid]]) {{""")
        lines.append(local)
        for k in range(batch):
            lines.append(f"    float z{k}=z[i+{k*m*m}u];")
        start = len(lines)
        data = tm.transform([tm.Wire(f"z{k}",lines) for k in range(batch)],e,2)
        ops += len(lines)-start
        for sign,base in zip(forms[2][g],outer,strict=True):
            if not sign:
                continue
            mode = "=" if g==0 else ("+=" if sign>0 else "-=")
            for offset,wire in zip(inner,data,strict=True):
                ops += int(g>0)
                lines.append(f"    out[j+{base+offset}u]{mode}{wire.name};")
        lines.append("}")
    assert ops==24*4**e+7*(3*e*4**e//4+4*(7**e-4**e))
    return "\n".join(lines)+"\n",ops


def specification(n,seed,cycles):
    assert n%8==0
    for e in range(3):
        tm.verify_maps(e)
    order = [[LABELS[vg.LABELS.index(k)] for k in row] for row in vg.rounds(seed,cycles)]
    methods = {"mps":[dict(gemm=[n,n,n,1],buffers=["a","b","out"])]}
    stats = {"mps":dict(leaf=n,products=n**3,linear=0,total=(2*n-1)*n*n)}
    files = {}
    space = 0
    for d,name in enumerate(LABELS[1:],1):
        path = f"d{d}.metal"
        files[path],ops = kernels(n,d)
        m = n>>d
        batch = 7**(d-1)
        space = max(space,4*batch*m*m)
        stages = methods[name] = []
        for g in range(7):
            stages += [
                dict(name=f"pack_{g}",source=path,threads=m*m,buffers=["a","b","x","y"]),
                dict(gemm=[m,m,m,batch],buffers=["x","y","z"]),
                dict(name=f"scatter_{g}",source=path,threads=m*m,buffers=["z","out"])]
        stats[name] = dict(leaf=m,products=7**d*m**3,linear=ops*m*m,
                           total=(7**d*(2*m-1)+ops)*m*m)
    buffers = dict(a="a",b="b",out=4*n*n,x=space,y=space,z=space)
    return dict(buffers=buffers,methods=methods,order=order,warmups=1),files,stats


def summarize(data):
    clocks = {}
    for key in ("samples_ms","submit_ms"):
        raw = data[key]
        assert set(raw)==set(LABELS)
        assert all(len(v)==len(data["order"]) and all(math.isfinite(x) and x>0 for x in v)
                   for v in raw.values())
        med = {k:median(v) for k,v in raw.items()}
        clocks[key] = dict(median_ms=med)
        for name in LABELS[1:]:
            pairs = [1-x/y for x,y in zip(raw[name],raw["mps"],strict=True)]
            clocks[key][name] = dict(time_saved=1-med[name]/med["mps"],
                                    median_paired_saving=median(pairs),wins=sum(x>0 for x in pairs))
    return clocks


def verify(root,n):
    """Keep only two input maps and one output row panel at a time."""
    def read(path):
        assert path.stat().st_size==n*n*4
        return np.memmap(path,mode="r",dtype="f4",shape=(n,n))
    a,b = read(root/"a"),read(root/"b")
    total = 0.
    diff = dict.fromkeys(LABELS,0.)
    worst = dict.fromkeys(LABELS,0.)
    for i in range(0,n,256):
        left = a[i:i+256].astype("f8")
        expected = np.empty((len(left),n),dtype="f8")
        for j in range(0,n,512):
            expected[:,j:j+512] = left@b[:,j:j+512].astype("f8")
        total += float(np.sum(expected**2))
        for k in LABELS:
            err = np.abs(read(root/(k+".bin"))[i:i+256]-expected)
            if not np.all(np.isfinite(err)):
                raise ArithmeticError(("nonfinite",k,i))
            diff[k] += float(np.sum(err**2))
            worst[k] = max(worst[k],float(np.max(err)))
    return {k:dict(entries=n*n,relative_frobenius=math.sqrt(diff[k]/total),
                   max_abs=worst[k],passed=math.sqrt(diff[k]/total)<sg.LIMIT,
                   sha256=sg.digest(root/(k+".bin"))) for k in LABELS}


def run(root,n,seed,cycles):
    plan,text,stats = specification(n,seed,cycles)
    size = 8*n*n+sum(x for x in plan["buffers"].values() if isinstance(x,int))
    print(n,"shared MiB",size/2**20,"rounds",len(plan["order"]),flush=True)
    if size>1356*2**20:
        raise RuntimeError("memory budget")
    tb.pressure()
    rng = np.random.default_rng(seed)
    for arg in ("a","b"):
        with (root/arg).open("wb") as out:
            for i in range(0,n,128):
                rng.standard_normal((128,n),dtype=np.float32).tofile(out)
    inputs = {x:sg.digest(root/x) for x in ("a","b")}
    for path,src in text.items():
        (root/path).write_text(src)
    (root/"plan.json").write_text(json.dumps(plan,sort_keys=True))
    tb.pressure()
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
    tb.pressure()
    errors = verify(root,n)
    data.update(inputs=inputs,shaders={p:tb.digest(s) for p,s in text.items()},stats=stats,
                plan_sha256=sg.digest(root/"plan.json"),n=n,seed=seed,limit=sg.LIMIT,
                cycles=cycles,errors=errors,start=start,end=end)
    print(n,"relative Frobenius", {k:v["relative_frobenius"] for k,v in errors.items()},flush=True)
    return data


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--size",type=int,required=True)
    ap.add_argument("--cycles",type=int,default=2)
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
                    scope="GPU-resident FP32 real AB including all packing and unpacking")
        with args.output.open("x") as f:
            json.dump(data,f,allow_nan=False,sort_keys=True,indent=2)
            f.write("\n")
    if not all(e["passed"] for e in data["errors"].values()):
        raise ArithmeticError("accuracy failure, results preserved")


if __name__=="__main__":
    main()
