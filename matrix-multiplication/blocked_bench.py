"""Compare streamed real tensors with direct, classical blocked and Strassen MPS."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

import real_tiles as rt
import stream_gemm as sg
import tile_bench as tb
import tile_maps as tm
import vendor_gemm as vg

HERE = sg.HERE
LABELS = ("mps","blocks2","blocks4","blocks8","two","three","strassen2","strassen3")
SOURCES = ("blocked_bench.py","blocked_mps.inc",*rt.SOURCES)


def runner():
    src = (HERE/"native_runner.mm").read_text()
    marker = "    check(shape.count == 4"
    assert src.count(marker)==1
    return src.replace(marker,(HERE/"blocked_mps.inc").read_text()+"\n"+marker)


def left(a,b,c,d):
    return a+d,c+d,a,d,a+b,c-a,b-d


def right(a,b,c,d):
    return a+d,a,b-d,c-a,d,a+b,c+d


def combine(p,q,r,s,t,u,v):
    return p+s-t+v,r+t,q+s,p-q+r+u


def forms():
    x,y,z = [[[fn(*(int(i==j) for i in range(k)))[h] for j in range(k)] for h in range(m)]
             for fn,k,m in ((left,4,7),(right,4,7),(combine,7,4))]
    for i in range(4):
        for j in range(4):
            for h in range(4):
                assert sum(x[g][i]*y[g][j]*z[h][g] for g in range(7))==int(
                    i%2==j//2 and i//2==h//2 and j%2==h%2)
    return x,y,list(zip(*z,strict=True))


def strassen(n,d):
    assert d in (2,3) and n%2**d==0
    e,m = d-1,n>>d
    lines = ["#include <metal_stdlib>","using namespace metal;"]
    local = f"    uint j=(i/{m}u)*{n}u+i%{m}u;"
    outer = [(n//2)*(r*n+c) for r in range(2) for c in range(2)]
    inner = [m*(r*n+c) for r,c in (tm.cell(k,e) for k in range(4**e))]
    x,y,z = forms()
    seen = set()
    ops = 0
    for g in range(7):
        lines += [f"""kernel void pack_{g}(device const float *a,device const float *b,
                device float *x,device float *y,uint i [[thread_position_in_grid]]) {{""",local]
        for row,arg,dst,fn in [(x[g],"a","x",left),(y[g],"b","y",right)]:
            for k,offset in enumerate(inner):
                terms = [("+" if sign>0 else "-")+f"{arg}[j+{base+offset}u]"
                         for sign,base in zip(row,outer,strict=True) if sign]
                ops += len(terms)-1
                lines.append(f"    float {arg}{k}="+''.join(terms).lstrip('+')+";")
            v = [tm.Wire(f"{arg}{k}",lines) for k in range(4**e)]
            shape = [4]*e
            start = len(lines)
            for j in range(e):
                v = tm.axis(v,shape,j,7,fn)
            ops += len(lines)-start
            for k,wire in enumerate(v):
                lines.append(f"    {dst}[i+{k*m*m}u]={wire.name};")
        lines += ["}",f"""kernel void scatter_{g}(device const float *z,device float *out,
                    uint i [[thread_position_in_grid]]) {{""",local]
        for k in range(7**e):
            lines.append(f"    float z{k}=z[i+{k*m*m}u];")
        v = [tm.Wire(f"z{k}",lines) for k in range(7**e)]
        shape = [7]*e
        start = len(lines)
        for j in reversed(range(e)):
            v = tm.axis(v,shape,j,4,combine)
        ops += len(lines)-start
        for sign,base in zip(z[g],outer,strict=True):
            if not sign:
                continue
            if base in seen:
                mode = "+=" if sign>0 else "-="
                ops += 4**e
            else:
                mode = "=" if sign>0 else "=-"
                seen.add(base)
            for offset,wire in zip(inner,v,strict=True):
                lines.append(f"    out[j+{base+offset}u]{mode}{wire.name};")
        lines.append("}")
    assert len(seen)==4 and ops==6*(7**d-4**d)
    return "\n".join(lines)+"\n",ops


def specification(n,seed,cycles):
    plan,text,stats = rt.specification(n,seed,1)
    plan["order"] = [[LABELS[tb.LABELS.index(k)] for k in row] for row in tb.orders(seed,cycles)]
    methods = plan["methods"]
    methods.pop("one")
    text.pop("d1.metal")
    stats.pop("one")
    for t in (2,4,8):
        key = f"blocks{t}"
        methods[key] = [dict(gemm=[n,t,i+1,j+1,h+1],buffers=["a","b","out"])
                        for i in range(t) for j in range(t) for h in range(t)]
        stats[key] = dict(stats["mps"],leaf=n//t,linear=(t-1)*n*n)
    for d,ref in [(2,"two"),(3,"three")]:
        key = f"strassen{d}"
        path = key+".metal"
        text[path],gates = strassen(n,d)
        methods[key] = [dict(s,source=path) if "source" in s else s for s in methods[ref]]
        m = n>>d
        stats[key] = dict(leaf=m,products=7**d*m**3,linear=gates*m*m,
                          total=(7**d*(2*m-1)+gates)*m*m)
    assert set(methods)==set(stats)==set(LABELS)
    return plan,text,stats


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
    ap.add_argument("--cycles",type=int,default=1)
    ap.add_argument("--seed",type=int,default=241220)
    ap.add_argument("--output",type=Path,required=True)
    args = ap.parse_args()
    if not __debug__ or args.output.exists() or args.cycles<1 or args.size%128 or args.size<128:
        ap.error("enable assertions, use new path, positive cycles and side a multiple of 128")
    hashes = {name:sg.digest(HERE/name) for name in SOURCES}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/"native_runner.mm").write_text(runner())
        subprocess.run(vg.BUILD+["-o",str(root/"driver")],cwd=root,check=True)
        data = run(root,args.size,args.size+args.seed,args.cycles)
        assert hashes=={name:sg.digest(HERE/name) for name in SOURCES}
        data.update(sources=hashes,runner_sha256=tb.digest(runner()),build=vg.BUILD,numpy=sg.np.__version__,
                    scope="GPU-resident FP32 real AB including all packing and unpacking")
        with args.output.open("x") as f:
            json.dump(data,f,allow_nan=False,sort_keys=True,indent=2)
            f.write("\n")
    if not all(e["passed"] for e in data["errors"].values()):
        raise ArithmeticError("accuracy failure, results preserved")


if __name__=="__main__":
    main()
