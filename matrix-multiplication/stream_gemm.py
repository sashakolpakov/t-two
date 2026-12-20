"""End-to-end Cartesian complex GEMM on two recursively composed tensor bases."""
import argparse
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

import stream_control
import stream_maps

HERE = Path(__file__).resolve().parent
LIMIT = 2e-4


def chunks(w,r,cap):
    """Split the test transpose into serial updates. One writer per row."""
    count = int(w[0])-1
    parts = [{} for _ in range((r+cap-1)//cap)]
    for j in range(count):
        for i,a,b in w[w[j]:w[j+1]].reshape(-1,3):
            k,p = divmod(int(i),cap)
            assert i<r
            parts[k].setdefault(j,[]).extend([p,int(a),int(b)])
    seen,words,specs = set(),[],[]
    for k,rows in enumerate(parts):
        if k==0:
            for j in set(range(count)).difference(*(set(piece) for piece in parts)):
                rows[j] = []
        offset = len(words)
        specs.append((k*cap,min(cap,r-k*cap),offset,len(rows)))
        words.extend([0]*(4*len(rows)))
        for j,v in sorted(rows.items()):
            h = len(words)
            words.extend(v)
            words[offset:offset+4] = [j,h,len(words),int(j in seen)]
            seen.add(j)
            offset += 4
    assert len(seen)==count and len(words)-4*sum(c[-1] for c in specs)==len(w)-count-1
    return np.array(words,dtype="u4"),specs


def manifest(axis):
    sizes = tuple(int(row[0])-1 for row in axis[0])
    assert tuple(int(row[0])-1 for row in axis[1])==sizes
    assert tuple(int(row[0])-1 for row in axis[2])==(1024,*sizes[:2])
    for i,slot in enumerate(axis):
        for j,data in enumerate(slot):
            start = int(data[0])
            num = (len(data)-start)//3
            bound = sizes[j] if i==2 else (1024,*sizes)[j]
            assert data[start-1]==len(data) and np.all(np.diff(data[:start].astype("i8"))>=0)
            assert np.all(data[start::3]<bound) and start+3*num==len(data)
    return dict(widths=sizes,nnz=[[(len(row)-int(row[0]))//3 for row in slot] for slot in axis])


def make_plan(root,n,catalog,methods,cap,order,warmups):
    k = n//1024
    D,T = k*k,1024*k*k
    buffers = dict(a="a",b="b",out=n*n*8)
    hashes = {}
    recipe = {}
    stats = {}

    def register(data):
        h = sha256(data).hexdigest()
        if h not in hashes:
            key = "map"+str(len(hashes))
            data.tofile(root/key)
            buffers[key] = hashes[h] = key
        return hashes[h]

    axis = {}
    for label,tables in catalog.items():
        stats[label] = manifest(tables)
        axis[label] = [[register(x) for x in row] for row in tables]

    def reserve(names,words):
        for name in names.split():
            buffers[name] = max(buffers.get(name,0),8*words)

    for method,(outer,inner) in methods.items():
        nl,ns,r = stats[outer]["widths"]
        ml,ms,f = stats[inner]["widths"]
        la,lb,lc = axis[outer]
        ma,mb,mc = axis[inner]
        table,spans = chunks(catalog[outer][2][2],r,cap)
        key = register(table)
        reserve("sa sb sum",ns*T)
        reserve("work",max(nl*T,f*cap*D))
        reserve("a1 b1",cap*D*max(1024,ms))
        reserve("a2 b2",cap*D*ml)
        stages = recipe[method] = []

        def step(name,threads,buf,*args,split=False):
            assert threads>0 and all(key in buffers for key in buf)
            # Only read-only map arguments may alias in a dispatch.
            assert all(buf.count(key)==1 or key.startswith("map") for key in buf)
            s = dict(name=name,threads=threads,source="shader.metal",buffers=buf,params=args)
            if split:
                s["split_after"] = True
            stages.append(s)

        for plane in range(3):
            for x,base,mid in (("a",la,"sa"),("b",lb,"sb")):
                step("lift",nl*T,[x,base[0],"work"],plane)
                step("map_one",ns*T,["work",base[1],mid],T)
            stages[-1]["split_after"] = True
            for idx,(start,batch,offset,active) in enumerate(spans):
                stride = batch*D
                step("expand",batch*T,["sa","sb",la[2],lb[2],"a1","b1"],start,batch)
                step("map_two",ml*stride,["a1","b1",ma[0],mb[0],"a2","b2"],stride)
                step("map_two",ms*stride,["a2","b2",ma[1],mb[1],"a1","b1"],stride)
                step("products",f*batch,["a1","b1",ma[2],mb[2],"work"],batch)
                step("map_one",ms*stride,["work",mc[2],"a1"],stride)
                step("map_one",ml*stride,["a1",mc[1],"a2"],stride)
                step("inner_out",batch*T,["a2",mc[0],"a1"],batch)
                step("scatter_sum",active*T,["a1",key,"sum"],offset,split=idx%4==3)
            step("map_one",nl*T,["sum",lc[1],"work"],T)
            step("finish",1024*T,["work",lc[0],"out"],plane,split=True)
    return dict(buffers=buffers,methods=recipe,order=order,warmups=warmups),stats


def shader(n):
    text = f"#define K {n//1024}u\n"
    for name,value in [("INVSQRT3",1/math.sqrt(3)),("SQRT3HALF",math.sqrt(3)/2)]:
        hi = float(np.float32(value))
        text += f"#define {name}_H {hi:.17e}f\n#define {name}_L {value-hi:.17e}f\n"
    return text+(HERE/"stream_gemm.metal").read_text()


def digest(path):
    with path.open("rb") as file:
        h = sha256()
        for blob in iter(lambda:file.read(1<<19),b""):
            h.update(blob)
    return h.hexdigest()


def operands(root,n,seed):
    rng = np.random.default_rng(seed)
    for label in ("a","b"):
        with (root/label).open("wb") as fp:
            for _ in range(n//128):
                rng.standard_normal((128,n,2),dtype=np.float32).tofile(fp)


def verify(root,n,labels):
    """Reference panels in complex128. Verify all entries with bounded RAM."""
    def read(label):
        path = root/label
        assert path.stat().st_size==n*n*8
        return np.memmap(path,mode="r",dtype="c8",shape=(n,n))
    a,b = read("a"),read("b")
    outputs = {m:read(m+".bin") for m in labels}
    worst = dict.fromkeys(labels,0.)
    diff = dict.fromkeys(labels,0.)
    total = 0.
    # Each panel reads all K entries and compares both methods.
    for j in range(0,n,512):
        right = b[:,j:j+512].astype("c16")
        for i in range(0,n,256):
            loc = np.s_[i:i+256,j:j+512]
            exact = a[i:i+256].astype("c16")@right
            total += float(np.sum(np.abs(exact)**2))
            for key,out in outputs.items():
                err = np.abs(out[loc]-exact)
                if not np.all(np.isfinite(err)):
                    raise ArithmeticError(("nonfinite",key,i,j))
                diff[key] += float(np.sum(err**2))
                worst[key] = max(worst[key],float(np.max(err)))
    return {method:dict(entries=n*n,relative_frobenius=math.sqrt(diff[method]/total),
                        max_abs=worst[method],passed=math.sqrt(diff[method]/total)<LIMIT,
                        sha256=digest(root/(method+".bin"))) for method in labels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size",type=int,default=4096,choices=[1024,2048,3072,4096])
    parser.add_argument("--rounds",type=int,default=4)
    parser.add_argument("--warmups",type=int,default=1)
    parser.add_argument("--batch",type=int,default=128)
    parser.add_argument("--packed",type=Path)
    parser.add_argument("--generator",type=Path,default=stream_control.GENERATOR)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=241220)
    args = parser.parse_args()
    if not __debug__ or args.output.exists() or not 16<=args.batch<=128 or args.warmups<1:
        parser.error("enable assertions, choose a new path, batch 16..128, warmups >=1")
    if args.rounds<0 or args.rounds%2:
        parser.error("use a nonnegative even round count")
    n = args.size
    order = []
    methods = {"lita":("original","original"),"shear":("free","pinned")}
    rng = Random(args.seed+n)
    for _ in range(args.rounds//2):
        labels = list(methods)
        rng.shuffle(labels)
        order.extend([labels,labels[::-1]])
    sources = ("native_runner.mm","stream_control.py","stream_maps.py","stream_gemm.metal",
               "stream_gemm.py","shear_potential.py","weighted_lita.py","path_shear.py",
               "matched_tables.py","lita_factored.py")
    hashes = {s:digest(HERE/s) for s in sources}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        build = ["clang++","-std=c++17","-O2","-fobjc-arc","-framework","Foundation",
                 "-framework","Metal","-framework","MetalPerformanceShaders","native_runner.mm"]
        subprocess.run(build+["-o",str(root/"driver")],cwd=HERE,check=True)
        control = (stream_control.load_packed(args.packed) if args.packed else
                   stream_control.generate(args.generator))
        axes = dict(original=control,free=stream_maps.build(0),pinned=stream_maps.build(1))
        (root/"shader.metal").write_text(shader(n))
        operands(root,n,args.seed+n)
        plan,stats = make_plan(root,n,axes,methods,args.batch,order,args.warmups)
        (root/"plan.json").write_text(json.dumps(plan,sort_keys=True))
        inputs = {v:digest(root/v) for v in plan["buffers"].values() if isinstance(v,str)}
        size = sum(v if isinstance(v,int) else (root/v).stat().st_size for v in plan["buffers"].values())
        print(n,size/(1<<20),"MiB for shared GPU buffers",args.rounds,"timed rounds",flush=True)
        assert size<1400*(1<<20)
        start = datetime.now(timezone.utc).isoformat()
        subprocess.run([str(root/"driver")],cwd=root,check=True)
        end = datetime.now(timezone.utc).isoformat()
        result = json.loads((root/"results.json").read_bytes())
        assert sum(result["buffer_bytes"].values())==size
        assert json.dumps(result.pop("methods"),sort_keys=True)==json.dumps(plan["methods"],sort_keys=True)
        print("Metal complete",result["samples_ms"],flush=True)
        errors = verify(root,n,methods)
        result.update(scope="Cartesian complex64 GEMM with three streamed real projections",
                      n=n,rank_pairs=methods,stats=stats,batch=args.batch,seed=args.seed+n,
                      start=start,end=end,inputs=inputs,build=build,numpy=np.__version__,
                      hashes=hashes,source_sha256=digest(root/"shader.metal"),
                      plan_sha256=digest(root/"plan.json"),errors=errors,limit=LIMIT,
                      products={m:3*(n//1024)**3*math.prod(stats[t]["widths"][2] for t in seq)
                                for m,seq in methods.items()})
        if args.rounds:
            for clock in ("samples_ms","submit_ms"):
                samples = result[clock]
                assert all(len(v)==args.rounds and min(v)>0 for v in samples.values())
                result["median_"+clock] = {m:median(seq) for m,seq in samples.items()}
        assert all(digest(HERE/x)==h for x,h in hashes.items())
        with args.output.open("x") as fp:
            json.dump(result,fp,sort_keys=True,indent=2)
            fp.write("\n")
        print(errors,flush=True)
        if not all(v["passed"] for v in errors.values()):
            raise ArithmeticError("accuracy threshold failed, diagnostic saved")


if __name__=="__main__":
    main()
