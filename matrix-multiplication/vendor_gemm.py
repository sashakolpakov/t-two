"""Interleaved full GEMM timings, two streamed tensors and two vendor GPU calls."""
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

import numpy as np

import stream_gemm as sg
import stream_maps

HERE = sg.HERE
LABELS = ("mps_basis","mps_gauss","tensor_float","tensor_compensated")
SOURCES = ("vendor_gemm.py","vendor_gemm.metal","native_runner.mm","stream_gemm.py",
           "stream_gemm.metal","stream_maps.py","shear_potential.py","path_shear.py",
           "weighted_lita.py")
BUILD = ["clang++","-std=c++17","-O2","-fobjc-arc","-framework","Foundation",
         "-framework","Metal","-framework","MetalPerformanceShaders","native_runner.mm"]


def plain(n):
    """Use one float per wire, preserving sparse addresses and group ownership."""
    src = sg.shader(n)
    a,b = src.index("typedef float2 Real;"),src.index("inline Real sparse(")
    src = src[:a]+"""typedef float Real;
inline Real plus2(Real a, Real b) {return a+b;}
inline Real times2(Real a, Real b) {return a*b;}
inline Real scale2(Real a, Real b) {return a*b;}
inline Real weight(device const uint *m,uint p) {return as_type<float>(m[p+1]);}
"""+src[b:]
    a,b = src.index("inline Real project("),src.index("kernel void lift(")
    src = src[:a]+"""inline Real project(float2 z,uint plane) {
    float h=z.y*INVSQRT3_H;
    return plane==0 ? z.x+h : (plane==1 ? 2*h : z.x-h);
}
"""+src[b:]
    src = src[:src.index("    if (plane==0) {",src.index("kernel void finish("))]+"""    if (plane==0) {
        out[index]=float2(v,0);
    } else if (plane==1) {
        float p=out[index].x;
        out[index]=float2(p-v,p);
    } else {
        float2 a=out[index];
        float w=a.y-v;
        out[index]=float2(a.x-0.5f*w,SQRT3HALF_H*w);
    }
}
"""
    old = "s=plus2(s,times2(x.x[i*K+t],y.x[t*K+j]));"
    assert src.count(old)==1
    return src.replace(old,"s=fma(x.x[i*K+t],y.x[t*K+j],s);")


def rounds(seed,cycles):
    """One balanced set has four orders and all 12 distinct ordered neighbors."""
    rng = Random(seed)
    out = []
    for _ in range(cycles):
        labels = list(LABELS)
        rng.shuffle(labels)
        block = [[labels[(j+k)%4] for j in (0,1,3,2)] for k in range(4)]
        rng.shuffle(block)
        out.extend(block)
    assert all(Counter(col)==Counter({k:cycles for k in LABELS}) for col in zip(*out))
    neighbors = Counter((x,y) for row in out for x,y in zip(row,row[1:]))
    assert len(neighbors)==12 and all(count==cycles for count in neighbors.values())
    return out


def inputs(root,n,axes,cycles,seed):
    """All methods share the same A, B, output and scratch allocations."""
    count = n*n
    method = {"tensor_compensated":("free","pinned")}
    plan,stats = sg.make_plan(root,n,axes,method,128,rounds(seed,cycles),1)
    b = plan["buffers"]
    methods = plan["methods"]
    methods["tensor_float"] = [dict(s,source="plain.metal") for s in methods["tensor_compensated"]]
    shaders = {"plain.metal":plain(n),"shader.metal":sg.shader(n),
               "vendor.metal":(HERE/"vendor_gemm.metal").read_text()}
    for path,code in shaders.items():
        (root/path).write_text(code)
    # Each variant owns the buffers exclusively until the command completes.
    # The three plane arrays may therefore reuse tensor workspace.
    required = {k:((root/v).stat().st_size if isinstance(v,str) else v) for k,v in b.items()}
    comp = sum(required.values())
    single = comp-sum(required[k]//2 for k in ("sa","sb","sum","work","a1","b1","a2","b2"))
    for key in ("sa","sb","work"):
        b[key] = max(b[key],12*count)
    for label,gauss in (("mps_basis",0),("mps_gauss",1)):
        def stage(name,buf):
            return dict(name=name,source="vendor.metal",threads=count,
                        buffers=buf.split(),params=[count,gauss])
        methods[label] = [
            stage("encode","a b sa sb"),
            dict(gemm=[n,n,n,3],buffers=["sa","sb","work"]),
            stage("decode","work out")]
    required = dict(tensor_compensated=comp,tensor_float=single,
                    mps_gauss=60*count,mps_basis=60*count)
    packed = {}
    for key,val in b.items():
        if isinstance(val,str):
            packed[key] = sg.digest(root/val)
    return plan,stats,required,packed,{path:sg.digest(root/path) for path in shaders}


def summary(result):
    timing = {}
    for clock in ("samples_ms","submit_ms"):
        raw = result[clock]
        assert set(raw)==set(LABELS)
        assert all(len(v)==len(result["order"]) and all(math.isfinite(x) and x>0 for x in v)
                   for v in raw.values())
        med = {name:median(v) for name,v in raw.items()}
        timing[clock] = dict(median_ms=med)
        for name in ("mps_basis","mps_gauss"):
            pairs = [x/y for x,y in zip(raw["tensor_compensated"],raw[name],strict=True)]
            timing[clock][name] = dict(median_ratio=med["tensor_compensated"]/med[name],
                                       median_paired_ratio=median(pairs),wins=sum(x>1 for x in pairs))
    return timing


def run(root,n,axes,cycles):
    seed = 241220+n
    sg.operands(root,n,seed)
    plan,stats,required,packed,shaders = inputs(root,n,axes,cycles,seed)
    prior = json.loads((HERE/f"stream-{n}.json").read_text())
    assert prior["seed"]==seed
    assert all(prior["inputs"][x]==packed[x] for x in ("a","b"))
    assert prior["source_sha256"]==shaders["shader.metal"]
    size = sum(v if isinstance(v,int) else (root/v).stat().st_size for v in plan["buffers"].values())
    print(n,"shared MiB",size/2**20,"rounds",4*cycles,flush=True)
    if size>1350*2**20:
        raise RuntimeError("unexpected memory budget")
    if subprocess.check_output(["sysctl","-n","kern.memorystatus_vm_pressure_level"]).strip()!=b"1":
        raise RuntimeError("memory pressure elevated before benchmark")
    (root/"plan.json").write_text(json.dumps(plan,sort_keys=True))
    start = datetime.now(timezone.utc).isoformat()
    subprocess.run([str(root/"driver")],cwd=root,check=True)
    end = datetime.now(timezone.utc).isoformat()
    data = json.loads((root/"results.json").read_bytes())
    assert sum(data["buffer_bytes"].values())==size
    assert json.dumps(data.pop("methods"),sort_keys=True)==json.dumps(plan["methods"],sort_keys=True)
    assert data["order"]==plan["order"] and data["warmups"]==plan["warmups"]
    assert not data["mps_allow_reduced_precision"] and not data["metal_fast_math"]
    print(n,"GPU medians",summary(data)["samples_ms"],flush=True)
    errors = sg.verify(root,n,LABELS)
    data.update(inputs=packed,shaders=shaders,required_bytes=required,summary=summary(data),
                plan_sha256=sg.digest(root/"plan.json"),n=n,seed=seed,stats=stats,limit=sg.LIMIT,
                cycles=cycles,errors=errors,start=start,end=end)
    print(n,"relative Frobenius", {k:v["relative_frobenius"] for k,v in errors.items()},flush=True)
    return data


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--size",type=int,required=True,choices=(2048,3072,4096))
    ap.add_argument("--cycles",type=int,default=2)
    ap.add_argument("--output",type=Path,required=True)
    args = ap.parse_args()
    if not __debug__ or args.output.exists() or args.cycles<1:
        ap.error("use assertions, a fresh path and a positive number of cycles")
    hashes = {name:sg.digest(HERE/name) for name in SOURCES}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(BUILD+["-o",str(root/"driver")],cwd=HERE,check=True)
        axes = dict(free=stream_maps.build(0),pinned=stream_maps.build(1))
        data = run(root,args.size,axes,args.cycles)
        assert hashes=={name:sg.digest(HERE/name) for name in SOURCES}
        data.update(sources=hashes,build=BUILD,numpy=np.__version__,
                    scope="GPU-resident Cartesian complex64 AB including projection and output")
        with args.output.open("x") as f:
            json.dump(data,f,sort_keys=True,indent=2)
            f.write("\n")
    bad = [name for name,v in data["errors"].items() if not v["passed"]]
    if bad:
        print("Failed variants excluded from valid performance claims",bad,flush=True)
    if any(k!="tensor_float" for k in bad):
        raise ArithmeticError("primary accuracy check failed, diagnostics preserved")


if __name__=="__main__":
    main()
