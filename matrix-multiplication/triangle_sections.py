"""Schedule the ordinary triangle part of the 32-by-32 complex block circuit.

Run with python3 -B triangle_sections.py --check for a host-only verification,
or --output NAME.json to compile the native driver and time all Metal variants.
"""
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations, permutations
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory
import argparse
import json
import subprocess

HERE = Path(__file__).resolve().parent
P, E = 1120, 240
N = P+2*E
LIMIT = 2e-6
SEED = 872031


def partitions():
    """Exact cover of the 35 lines by seven partitions of the 15 differences."""
    lines = sorted({tuple(sorted((p,q,p^q))) for p,q in combinations(range(1,16),2)})
    def partition(left, chosen):
        if not left:
            yield tuple(chosen)
            return
        i = min(left)
        for line in lines:
            if i in line and left.issuperset(line):
                yield from partition(left.difference(line),chosen+[line])

    rows = list(partition(set(range(1,16)),[]))
    def cover(left, chosen):
        if not left:
            yield chosen
            return
        i = min(left)
        for row in rows:
            if i in row and left.issuperset(row):
                yield from cover(left.difference(row),chosen+[row])
    return next(cover(set(lines),[]))


def edge(i,j):
    if i==j:
        raise ValueError("diagonal")
    return 16*((i^j)-1)+i


def schedule():
    """Each column routes a current mixed product, predecessor and two neighbors."""
    dirs, routes, origins = [], [], {}
    for pack in partitions():
        for reverse in (False,True):
            slots = [None]*15
            for p,q,r in pack:
                if reverse:
                    q,r = r,q
                # The canonical triangle starts at 0. Every translation is free.
                t = 16*len(dirs)
                edges = [edge(0,p),edge(p,r),edge(r,0)]
                dirs.append(edges+[0])
                for j,e in enumerate(edges):
                    prev = (j-1)%3
                    off = e%16
                    assert slots[e//16] is None
                    slots[e//16] = (j*P+t+off,prev*P+t+off,edges[prev]^off,edges[(j+1)%3]^off)
                for x in range(16):
                    a,b,c = x,p^x,r^x
                    for key in ((a,b,c),(b,c,a),(c,a,b)):
                        assert key not in origins
                        origins[key] = t+x
            assert all(slots)
            routes.extend(slots)
    assert len(dirs)==70 and len(routes)==14*15 and len(origins)==3360
    assert set(origins)==set(permutations(range(16),3))
    # Decode the table at all starting vertices and compare each of the
    # 14 rounds against actual labeled edges and the rotation of the cycle.
    for a,b in permutations(range(16),2):
        seen = set()
        d = edge(a,b)
        for t in range(14):
            m,w,prev,nxt = [u^a for u in routes[15*t+d//16]]
            c = prev%16
            j,pure = divmod(m,P)
            assert edge(c,a)==prev and edge(b,c)==nxt
            assert pure==origins[a,b,c] and w==((j-1)%3)*P+pure
            assert [u^(pure%16) for u in dirs[pure//16][:3]]==[
                (d,nxt,prev)[(k-j)%3] for k in range(3)]
            seen.add(c)
        assert seen==set(range(16))-{a,b}
    return dirs,routes,origins


def methods(n):
    def stage(name,buf,threads,*args):
        spec = dict(name=name,source="triangle_sections.metal",buffers=buf.split(),threads=threads*n)
        if args:
            spec["params"] = list(args)
        return spec
    tail = stage("gather","z routes out",N,N)
    return {
        "staged":[stage("expand","a b dirs x y",4*P),stage("tiles","x y z",4*P),tail],
        "fused":[stage("fuse","a b dirs z",4*P),tail],
        "cycle":[stage("cycle4","a b dirs z out",P),stage("gather","z routes out",2*E,2*E)],
        "rounds":[stage("parallel14","a b routes out",256)]
    }


def pack(x):
    # logical [index,coordinate,row,column] -> [bundle,row,origin,coordinate,column]
    return x.reshape(-1,16,2,4,4).transpose(0,3,1,2,4).copy()


def reference(a,b,origins):
    """Float64 oracle, one original (i,j,k) at a time. No three-product formula."""
    import numpy as np
    def mul(x,y):
        u,v = x[:,0],x[:,1]
        c,d = y[:,0],y[:,1]
        return np.stack((u@c-v@d,u@d+v@c-v@d),axis=1)
    out = np.zeros_like(a)
    out[:P] = mul(a[:P],b[:P])
    for i,j,k in permutations(range(16),3):
        p = origins[i,j,k]
        # Left starts on jk, right on ij, test on ki.
        x = (a[P+edge(j,k)]+a[P+E+edge(k,i)]-a[p])[None]
        y = (b[P+edge(i,j)]+b[P+E+edge(j,k)]-b[p])[None]
        value = mul(x,y)[0]
        out[p] -= value
        out[P+edge(k,i)] += value
        out[P+E+edge(i,j)] += value
    return out


def inputs(root,n,origins,seed,integer):
    import numpy as np
    rng = np.random.default_rng(seed)
    for name in "ab":
        with (root/name).open("wb") as fp:
            for i in range(n):
                shape = (N,2,4,4)
                x = (rng.integers(-4,5,size=shape).astype("f4") if integer else
                     rng.standard_normal(shape,dtype="f4"))
                pack(x).tofile(fp)
    raw = [np.memmap(root/name,mode="r",dtype="f4",shape=(n,N//16,4,16,2,4))
           for name in "ab"]
    with (root/"ref").open("wb") as fp:
        for i in range(n):
            a,b = [m[i].transpose(0,2,3,1,4).reshape(N,2,4,4).astype("f8") for m in raw]
            ans = reference(a,b,origins)
            pack(-ans if i%2 else ans).tofile(fp)


def digest(file):
    with file.open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(262144),b""):
            h.update(block)
        return h.hexdigest()


def verify(root,name,n,integer):
    import numpy as np
    path = root/(name+".bin")
    assert path.stat().st_size==128*N*n
    worst = num = den = 0.
    with path.open("rb") as result,(root/"ref").open("rb") as ref:
        for _ in range(n):
            x = np.fromfile(result,dtype="f4",count=N*32)
            y = np.fromfile(ref,dtype="f8",count=N*32)
            if not np.all(np.isfinite(x)):
                raise ArithmeticError((name,"nonfinite"))
            err = x-y
            num += np.sum(err**2)
            den += np.sum(y**2)
            worst = max(worst,float(abs(err).max()))
    rel = float((num/den)**0.5)
    if (integer and worst!=0) or not rel<=LIMIT:
        raise ArithmeticError((name,rel,worst))
    return dict(relative_frobenius=rel,max_abs=worst,sha256=digest(path),entries=n*N*32)


def run(root,n,integer,repeats,warmups,seed):
    import numpy as np
    dirs,routes,origins = schedule()
    np.array(dirs,dtype="u2").tofile(root/"dirs")
    np.array(routes,dtype="u2").tofile(root/"routes")
    inputs(root,n,origins,seed,integer)
    buf = dict(a="a",b="b",dirs="dirs",routes="routes",out=N*n*128,
               x=P*4*n*128,y=P*4*n*128,z=P*4*n*128)
    test = methods(n)
    order = []
    labels = list(test)
    rng = Random(seed)
    for _ in range(repeats//2):
        rng.shuffle(labels)
        order.extend([labels[:],labels[::-1]])
    plan = dict(buffers=buf,methods=test,order=order,warmups=warmups)
    (root/"plan.json").write_text(json.dumps(plan))
    subprocess.run([str(root/"runner")],cwd=root,check=True)
    result = json.loads((root/"results.json").read_text())
    result.update(sections=n,integer=integer,seed=seed,
                  inputs={k:digest(root/k) for k in ("a","b","dirs","routes","ref")},
                  accuracy={k:verify(root,k,n,integer) for k in test})
    if len({r["sha256"] for r in result["accuracy"].values()})!=1:
        raise ArithmeticError("not bitwise matched")
    for key in ("samples_ms","submit_ms"):
        data = result[key]
        result["median_"+key] = {k:median(seq) for k,seq in data.items()}
    print(n,"sections, Metal ms",result["median_samples_ms"],"errors",result["accuracy"]["staged"],flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--check",action="store_true")
    action.add_argument("--output",type=Path)
    ap.add_argument("--sections",nargs="+",type=int,default=[16,32])
    ap.add_argument("--rounds",type=int,default=20)
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    schedule()
    print("All 3360 triples verified in 14 collision-free rounds",flush=True)
    if args.check:
        return
    if args.rounds<2 or args.rounds%2 or any(n<2 or n>32 or n%2 for n in args.sections):
        ap.error("use even sizes from 2 to 32 and an even number of rounds")
    import numpy as np
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = ["triangle_sections.metal","triangle_sections.py","native_runner.mm"]
        hashes = {x:digest(HERE/x) for x in src}
        (root/src[0]).write_bytes((HERE/src[0]).read_bytes())
        build = ["clang++","-std=c++17","-O2","-fobjc-arc","-framework","Foundation",
                 "-framework","Metal","-framework","MetalPerformanceShaders","native_runner.mm"]
        subprocess.run(build+["-o",str(root/"runner")],cwd=HERE,check=True)
        report = dict(sources=hashes,build=build,numpy=np.__version__,threshold=LIMIT,
                      start=datetime.now(timezone.utc).isoformat(),
                      scope="First-axis ordinary triangle sections, 4x4 leaves, encoded FP32")
        report["integer"] = run(root,2,True,2,1,SEED)
        report["cases"] = [run(root,n,False,args.rounds,3,SEED+n) for n in args.sections]
        assert all(digest(HERE/x)==v for x,v in hashes.items())
        report["end"] = datetime.now(timezone.utc).isoformat()
        with args.output.open("x") as f:
            json.dump(report,f,sort_keys=True,indent=2)
            f.write("\n")


if __name__=="__main__":
    main()
