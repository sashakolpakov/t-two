"""Check the streamed GEMM receipts and count sparse-map use at each level."""
from argparse import ArgumentParser
from collections import Counter
from itertools import permutations
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import json
import math
import numpy as np

import stream_control
import stream_gemm as gs
import stream_maps


def units(axis):
    """One use of all three factorizations at a single scalar position."""
    out = Counter()
    for slot in axis:
        for a in slot:
            start = int(a[0])
            parts = a[start:].reshape(-1,3)
            unit = ((np.abs(parts[:,1].view("f4"))==1)&(parts[:,2].view("f4")==0))
            active = int(np.count_nonzero(np.diff(a[:start])))
            out.update(entries=len(parts),sums=len(parts)-active,
                       scales=len(parts)-int(unit.sum()))
    return out


def count(k,outer,inner,data):
    d,t,n = k*k,1024*k*k,1024*k
    r,q = (int(x[0][2][0])-1 for x in (outer,inner))
    a,b = units(outer),units(inner)
    entries,sums,scales = [3*(t*a[j]+r*d*b[j]) for j in ("entries","sums","scales")]
    products = 3*r*q*k**3
    # Input projections are computed at each use by the first sparse lift.
    # Across the three planes a coefficient sees X+h, 2h, X-h. Count three
    # evaluations of h=Y/sqrt(3), the doubling and two additions. The
    # return uses P-Q, P-S, the half scale, one subtraction and one scale.
    first = sum((len(x[0])-int(x[0][0]))//3 for x in outer[:2])
    convert = 6*t*first+5*n*n
    linear = sums+scales+3*r*q*d*(k-1)+convert
    assert data==products
    return dict(entries=entries,linear=linear,products=products,conversion=convert,
                map_sums=sums,map_scales=scales)


def review(path,axes):
    data = json.loads(path.read_text())
    n = data["n"]
    print(n,data["device"])
    for filename,h in data["hashes"].items():
        assert gs.digest(gs.HERE/filename)==h
    assert gs.sha256(gs.shader(n).encode()).hexdigest()==data["source_sha256"]
    assert json.loads(json.dumps({k:gs.manifest(v) for k,v in axes.items()}))==data["stats"]
    order = data["order"]
    specs = {"lita":["original","original"],"shear":["free","pinned"]}
    if "equal" in data["rank_pairs"]:
        specs["equal"] = ["pinned","pinned"]
        assert len(order)==6 and set(map(tuple,order))==set(permutations(specs))
    assert data["rank_pairs"]==specs
    assert data["limit"]==gs.LIMIT and not data["metal_fast_math"]
    assert data["warmups"]>=1 and data["threads_per_threadgroup"]==256
    with TemporaryDirectory() as directory:
        root = Path(directory)
        # Buffer IDs follow first use in the original construction order.
        # The result JSON sorts method names alphabetically on disk.
        plan,_ = gs.make_plan(root,n,axes,specs,data["batch"],order,data["warmups"])
        assert gs.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()==data["plan_sha256"]
        rng = np.random.default_rng(data["seed"])
        checks = {}
        for label in ("a","b"):
            h = gs.sha256()
            for _ in range(n//128):
                h.update(rng.standard_normal((128,n,2),dtype=np.float32))
            checks[label] = h.hexdigest()
        sizes = {}
        for key,v in plan["buffers"].items():
            if isinstance(v,int):
                sizes[key] = v
            elif v in ("a","b"):
                sizes[key] = n*n*8
            else:
                sizes[key] = (root/v).stat().st_size
                checks[v] = gs.digest(root/v)
        assert checks==data["inputs"] and sizes==data["buffer_bytes"]
        print("plan, tables, operands verified, shared MiB",sum(sizes.values())/2**20)
    assert len(order)>=2 and len(order)%2==0
    assert all(a==b[::-1] for a,b in zip(order[::2],order[1::2],strict=True))
    for method,(a,b) in data["rank_pairs"].items():
        bill = count(n//1024,axes[a],axes[b],data["products"][method])
        error = data["errors"][method]
        assert error["passed"] and error["entries"]==n*n and error["relative_frobenius"]<=gs.LIMIT
        print(method,bill,error["relative_frobenius"])
    for key in ("samples_ms","submit_ms"):
        pairs = data[key]
        assert set(pairs)==set(specs)
        assert all(sorted(x)==sorted(pairs) for x in order)
        assert all(len(seq)==len(order) and all(x>0 and math.isfinite(x) for x in seq)
                   for seq in pairs.values())
        med = {k:median(v) for k,v in pairs.items()}
        assert med==data["median_"+key]
        print(key,med)
        for method in list(specs)[1:]:
            ratios = [a/b for a,b in zip(pairs[method],pairs["lita"],strict=True)]
            print(method,"reduction %",100*(1-med[method]/med["lita"]),
                  "paired median reduction %",100*(1-median(ratios)),
                  "faster",sum(x<1 for x in ratios),"/",len(order))


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("paths",nargs="+",type=Path)
    parser.add_argument("--packed",type=Path)
    parser.add_argument("--generator",type=Path,default=stream_control.GENERATOR)
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    ref = stream_control.load_packed(args.packed) if args.packed else stream_control.generate(args.generator)
    axes = dict(original=ref,free=stream_maps.build(False),pinned=stream_maps.build(True))
    c,o,i = (units(axes[x])["entries"] for x in ("original","free","pinned"))
    assert (c,o,i)==(175713,157167,163116)
    old = 3*(1024+14180)*c
    new = 3*(1024*o+14186*i)
    assert (old,new)==(8014621356,7424707752)
    print("per k^2, sparse coefficient applications",old,new,100*(1-new/old),"% removed")
    prices = {}
    for name,x,y in [("lita","original","original"),("shear","free","pinned"),
                     ("equal","pinned","pinned")]:
        p,q = axes[x],axes[y]
        products = 3*(int(p[0][2][0])-1)*(int(q[0][2][0])-1)
        bill = count(1,p,q,products)
        print(name,"per k^2",bill)
        prices[name] = bill["linear"],products
    assert prices["equal"]==(6647492396,603217200)
    assert prices["equal"][0]<prices["lita"][0] and prices["equal"][1]==prices["lita"][1]
    a,r = prices["lita"]
    b,s = prices["shear"]
    assert a-b==1677374514 and s-r==255240
    assert (2*3286-1)*(s-r)<a-b<(2*3287-1)*(s-r)
    for p in args.paths:
        review(p,axes)
