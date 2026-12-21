"""Balanced native FP32 runs with mathematical controls, including Strassen."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from random import Random
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

import blocked_bench as bb
import orbit_maps as om
import stream_gemm as sg
import tile_bench as tb
import vendor_gemm as vg

HERE = sg.HERE
SOURCES = ("rank_duel.py","orbit_maps.py","native_runner.mm","blocked_bench.py",
           "real_tiles.py","stream_gemm.py","tile_bench.py","tile_maps.py","vendor_gemm.py")
LILLE = ("balance48.py","catalogue.py","tile_basis.py","four_left.py","four_right.py",
         "four_maps.py","four_reuse.py","triple_sharing.py","weighted_lita.py")


def orders(labels,seed,cycles):
    n = len(labels)
    assert n>=2 and n%2==0 and len(set(labels))==n
    rng = Random(seed)
    order = []
    for _ in range(cycles):
        names = list(labels)
        rng.shuffle(names)
        start = [0]+[j for i in range(1,n//2) for j in (i,-i)]+[n//2]
        block = [[names[(j+k)%n] for j in start] for k in range(n)]
        rng.shuffle(block)
        order.extend(block)
    assert all(Counter(col)==Counter({k:cycles for k in labels}) for col in zip(*order))
    adj = Counter((x,y) for row in order for x,y in zip(row,row[1:]))
    assert len(adj)==n*(n-1) and set(adj.values())=={cycles}
    return order


def archive(source):
    import four_reuse as fr
    import catalogue
    import balance48
    assert source and sg.digest(source)==catalogue.CATALOGUE[4][1]
    old = [fr.shorten(t,i) for i,t in enumerate(fr.aligned(source))]
    original = balance48.trace_rows(source,False)
    plans = [fr.four_maps.share(slot) for slot in original]
    fr.four_maps.reweight(plans)
    fr.four_maps.check(plans,list(zip(*original)),410)
    new = [fr.four_maps.circuit(*p) for p in plans]
    for t in (old,new):
        catalogue.verify(4,list(zip(*map(fr.four_left.vectors,t))))
    return {"l":old,"g":new}


def specification(n,labels,seed,cycles,source):
    order = orders(labels,seed,cycles)
    text,stats,methods = {},{},{}
    space = 0
    tapes = archive(source) if any(k.startswith(("g","l")) for k in labels) else {}
    for name in labels:
        kind,d = name[:-1],int(name[-1])
        m = n>>d
        if kind=="fixed":
            assert d in (2,3)
            path = f"fixed{d}.metal"
            code,ops = bb.strassen(n,d)
            stages = []
            batch = 7**(d-1)
            for g in range(7):
                stages.extend([dict(name=f"pack_{g}",source=path,threads=m*m,buffers=["a","b","x","y"]),
                               dict(gemm=[m,m,m,batch],buffers=["x","y","z"]),
                               dict(name=f"scatter_{g}",source=path,threads=m*m,buffers=["z","out"])])
            row = dict(leaf=m,batch=batch,groups=7,products=7**d*m**3,linear=ops*m*m,
                       total=(7**d*(2*m-1)+ops)*m*m)
        else:
            if kind not in tapes:
                assert kind and set(kind)<=set("sqz")
                for k in set(kind):
                    om.check_binary(k)
            path,code,stages,row = om.metal(n,d,kind,tapes.get(kind))
        text[path],methods[name],stats[name] = code,stages,row
        space = max(space,4*row["batch"]*m*m)
    buffers = dict(a="a",b="b",out=4*n*n,x=space,y=space,z=space)
    return dict(buffers=buffers,methods=methods,order=order,warmups=1),text,stats


def summarize(data):
    result = {}
    for clock in ("samples_ms","submit_ms"):
        samples = data[clock]
        assert set(samples)==set(data["order"][0])
        assert all(len(xs)==len(data["order"]) and all(math.isfinite(x) and x>0 for x in xs)
                   for xs in samples.values())
        med = {k:median(v) for k,v in samples.items()}
        best = min((k for k in med if k.startswith("fixed") or set(k[:-1])=={"s"}),key=med.get)
        stats = result[clock] = dict(median_ms=med,fastest_standard=best,against_best={})
        for k,v in samples.items():
            xs = [1-x/y for x,y in zip(v,samples[best],strict=True)]
            stats["against_best"][k] = dict(time_saved=1-med[k]/med[best],
                paired_saving=median(xs),wins=sum(x>0 for x in xs))
    return result


def verify(root,n,labels):
    """Keep only two input maps and one output row panel at a time."""
    def read(path):
        assert path.stat().st_size==n*n*4
        return np.memmap(path,mode="r",dtype="f4",shape=(n,n))
    a,b = read(root/"a"),read(root/"b")
    total = 0.
    diff = dict.fromkeys(labels,0.)
    worst = dict.fromkeys(labels,0.)
    for i in range(0,n,256):
        left = a[i:i+256].astype("f8")
        expected = np.empty((len(left),n),dtype="f8")
        for j in range(0,n,512):
            expected[:,j:j+512] = left@b[:,j:j+512].astype("f8")
        total += float(np.sum(expected**2))
        for k in labels:
            err = np.abs(read(root/(k+".bin"))[i:i+256]-expected)
            if not np.all(np.isfinite(err)):
                raise ArithmeticError(("nonfinite",k,i))
            diff[k] += float(np.sum(err**2))
            worst[k] = max(worst[k],float(np.max(err)))
    return {k:dict(entries=n*n,relative_frobenius=math.sqrt(diff[k]/total),
                   max_abs=worst[k],passed=math.sqrt(diff[k]/total)<sg.LIMIT,
                   sha256=sg.digest(root/(k+".bin"))) for k in labels}


def run(root,n,seed,cycles,labels,source,engine):
    plan,text,stats = engine(n,labels,seed,cycles,source)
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
    print(n,"GPU",data["summary"]["samples_ms"]["median_ms"],flush=True)
    tb.pressure()
    errors = verify(root,n,labels)
    data.update(inputs=inputs,shaders={p:tb.digest(s) for p,s in text.items()},stats=stats,
                plan_sha256=sg.digest(root/"plan.json"),n=n,seed=seed,limit=sg.LIMIT,
                cycles=cycles,errors=errors,start=start,end=end)
    print(n,"relative Frobenius", {k:v["relative_frobenius"] for k,v in errors.items()},flush=True)
    return data


def main(engine=specification,additional=()):
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--size",type=int,required=True)
    ap.add_argument("--seed",type=int,default=138927)
    ap.add_argument("--cycles",type=int,default=1)
    ap.add_argument("--source",type=Path)
    ap.add_argument("--labels",nargs="+",required=True)
    ap.add_argument("--output",type=Path,required=True)
    args = ap.parse_args()
    if not __debug__ or args.output.exists() or args.cycles<1 or args.size%128 or args.size<128:
        ap.error("enable assertions, use new path, positive cycles and side a multiple of 128")
    sources = SOURCES+additional+(LILLE if args.source else ())
    hashes = {name:sg.digest(HERE/name) for name in sources}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(vg.BUILD+["-o",str(root/"driver")],cwd=HERE,check=True)
        data = run(root,args.size,args.size+args.seed,args.cycles,args.labels,args.source,engine)
        assert hashes=={name:sg.digest(HERE/name) for name in sources}
        data.update(sources=hashes,build=vg.BUILD,numpy=np.__version__,labels=args.labels,
                    archive=sg.digest(args.source) if args.source else None,
                    scope="GPU-resident FP32 real AB including all packing and unpacking")
        with args.output.open("x") as f:
            json.dump(data,f,allow_nan=False,sort_keys=True,indent=2)
            f.write("\n")
    if not all(e["passed"] for e in data["errors"].values()):
        raise ArithmeticError("accuracy failure, results preserved")


if __name__=="__main__":
    main()
