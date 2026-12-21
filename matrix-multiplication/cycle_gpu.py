"""Four-way full real FP32 products on one Metal queue, using rank_duel's protocol."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from math import isqrt
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import json
import re
import subprocess

import numpy as np

import cycle_eight as ce
import cycle_metal as cm
import rank_duel as rd

LABELS = ("cycle","standard","fixed3","mps")
SOURCES = rd.SOURCES+("cycle_metal.py","cycle_control.py","cycle_gpu.py","cycle_eight.py")
HERE = rd.HERE


def counts(t, binary):
    r, left, right, test = ce.cost(t)
    m, d = t+2, t+1
    k = 16 if binary else 8
    n = 2*t*t*k
    # Binary operand preparation and final adjoint act outside the grid.
    exterior = 6*(n//2)**2 if binary else 0
    inner = 12*64*r if binary else 0
    dots = r*(7 if binary else 1)
    base = 960*dots + exterior + inner
    # The Metal passes keep zero-extended entries in the linear maps.
    # Charge even the += into an initially empty destination.
    strips = m//cm.rows_per_batch(t,binary)
    adds = dict(axes=4*(2*(t-1)+t)*(d**4-t**4), stars=3*(3+strips)*m**5,
                point_inputs=2*r, first_projection=2*(m-1)*m**5,
                second_projection=8*m*d**4)
    return dict(t=t,binary=binary,strips=strips,leaf=8,live=r,points=m**6,tiles=dots,
                products=512*dots,ideal=base+k*k*(left+right+test),
                grid_adds={key:v*k*k for key,v in adds.items()},
                exterior=exterior,inner=inner,total=base+k*k*sum(adds.values()))


def strassen(n, depth):
    k = n>>depth
    dots = 7**depth
    return dict(leaf=k,depth=depth,tiles=dots,products=k**3*dots,
                total=(dots*(2*k-1)+6*(dots-4**depth))*k*k)


def reserve(pool, space, stages):
    # Timed methods never overlap. Pair their scratch buffers by size.
    keys = sorted(pool,key=pool.get,reverse=True)
    mapping = {}
    for i,name in enumerate(sorted(space,key=space.get,reverse=True)):
        key = keys[i] if i<len(keys) else "tmp"+str(i)
        pool[key] = max(pool.get(key,0),space[name])
        mapping[name] = key
    for stage in stages:
        stage["buffers"] = [mapping.get(k,k) for k in stage["buffers"]]
    return stages


def specification(n, seed, cycles):
    import cycle_control
    # For powers of two, pick the supported even t and a single binary
    # digit exactly when the number of bits requires it.
    assert 128<=n<=8192 and n&(n-1)==0
    binary = (n.bit_length()-1)%2
    t = isqrt(n//(16*(1+binary)))
    assert 16*t*t*(1+binary)==n
    ce.check_pairs()
    code, stages, space = cm.build(t,binary)
    text = {"torsor.metal":code}
    pool, methods = {},{}
    methods["cycle"] = reserve(pool,space,stages)
    code, stages, space = cycle_control.build(n)
    text["standard.metal"] = cm.HEADER+code
    for stage in stages[:-1]:
        if stage["name"]=="std_add" and stage["buffers"][-1]=="out":
            stage["split_after"] = True
    methods["standard"] = reserve(pool,space,stages)
    plan, shaders, _ = rd.specification(n,["fixed2","fixed3"],seed,1,None)
    text["fixed3.metal"] = shaders["fixed3.metal"]
    space = {k:plan["buffers"][k] for k in ("x","y","z")}
    methods["fixed3"] = reserve(pool,space,plan["methods"]["fixed3"])
    methods["mps"] = [dict(gemm=[n,n,n,1],buffers=["a","b","out"])]
    stats = dict(cycle=counts(t,binary),standard=strassen(n,n.bit_length()-4),
                 fixed3=strassen(n,3),mps=strassen(n,0))
    for name,steps in methods.items():
        stats[name]["stages"] = len(steps)
    return dict(buffers=dict(a="a",b="b",out=4*n*n,**pool),methods=methods,
                order=rd.orders(LABELS,seed,cycles),warmups=1),text,stats


def summary(data):
    out = {}
    for key in ("samples_ms","submit_ms"):
        samples = data[key]
        assert set(samples)==set(LABELS)
        assert all(len(x)==len(data["order"]) and all(0<y<float("inf") for y in x)
                   for x in samples.values())
        result = dict(median_ms={k:median(x) for k,x in samples.items()})
        for ref in LABELS[1:]:
            ratios = [x/y for x,y in zip(samples["cycle"],samples[ref],strict=True)]
            result[ref] = dict(paired_ratio=median(ratios),wins=sum(x<1 for x in ratios))
        out[key] = result
    return out


def check_memory(size):
    rd.tb.pressure()
    info = subprocess.check_output(["memory_pressure"],text=True)
    free = int(re.search(r"System-wide memory free percentage: (\d+)%",info)[1])
    if size>3000*2**20 or free<25 or (size>2**31 and free<44):
        raise RuntimeError(("memory guard",size,free))
    return free


def source_hashes():
    return {name:rd.sg.digest(HERE/name) for name in SOURCES}

def run(root,n,seed,cycles,integer):
    hashes = source_hashes()
    plan,text,stats = specification(n,seed,cycles)
    size = 8*n*n+sum(x for x in plan["buffers"].values() if isinstance(x,int))
    print(n,"shared MiB",size/2**20,"rounds",len(plan["order"]),flush=True)
    check_memory(size)
    rng = np.random.default_rng(seed)
    for arg in ("a","b"):
        with (root/arg).open("wb") as out:
            for i in range(0,n,128):
                panel = (rng.integers(-1,2,(128,n)).astype("f4") if integer
                         else rng.standard_normal((128,n),dtype="f4"))
                panel.tofile(out)
    inputs = {x:rd.sg.digest(root/x) for x in ("a","b")}
    for path,src in text.items():
        (root/path).write_text(src)
    (root/"plan.json").write_text(json.dumps(plan,sort_keys=True))
    free = check_memory(size)
    start = datetime.now(timezone.utc).isoformat()
    subprocess.run([str(root/"driver")],cwd=root,check=True)
    end = datetime.now(timezone.utc).isoformat()
    data = json.loads((root/"results.json").read_bytes())
    assert sum(data["buffer_bytes"].values())==size
    assert data.pop("methods")==plan["methods"]
    assert data["order"]==plan["order"] and data["warmups"]==plan["warmups"]
    assert not data["mps_allow_reduced_precision"] and not data["metal_fast_math"]
    data["summary"] = summary(data)
    print(n,"GPU",data["summary"]["samples_ms"]["median_ms"],flush=True)
    rd.tb.pressure()
    errors = rd.verify(root,n,LABELS)
    assert hashes==source_hashes()
    data.update(inputs=inputs,shaders={p:rd.tb.digest(s) for p,s in text.items()},stats=stats,
                plan_sha256=rd.sg.digest(root/"plan.json"),n=n,seed=seed,limit=rd.sg.LIMIT,
                cycles=cycles,errors=errors,start=start,end=end,integer=integer,
                sources=hashes,build=rd.vg.BUILD,numpy=np.__version__,labels=LABELS,
                free_pct_before=free,scope="Resident real FP32 AB including all transforms")
    print(n,"relative Frobenius",{k:v["relative_frobenius"] for k,v in errors.items()},flush=True)
    return data


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--size",type=int,required=True)
    ap.add_argument("--seed",type=int,default=138927)
    ap.add_argument("--cycles",type=int,default=1)
    ap.add_argument("--integer",action="store_true")
    ap.add_argument("--output",type=Path,required=True)
    args = ap.parse_args()
    if (not __debug__ or args.cycles<1 or args.output.exists()
            or (args.integer and args.size>512)):
        ap.error("use assertions, positive cycles, a fresh path and integer tests through 512")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(rd.vg.BUILD+["-o",str(root/"driver")],cwd=HERE,check=True)
        data = run(root,args.size,args.seed,args.cycles,args.integer)
        with args.output.open("x") as f:
            json.dump(data,f,allow_nan=False,sort_keys=True,indent=2)
            f.write("\n")
        if not all(e["passed"] and (not args.integer or e["max_abs"]==0)
                   for e in data["errors"].values()):
            raise ArithmeticError("accuracy check failed, see saved record")


if __name__=="__main__":
    main()
