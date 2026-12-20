"""Recompare the triangle schedules and both path layouts in balanced orders."""
import argparse
from datetime import datetime, timezone
from itertools import permutations
import json
from pathlib import Path
from random import Random
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

import path_sections as lanes
import path_tiles as tiles
import triangle_sections as tri
from path_sections import HERE, digest


def balanced(labels,seed):
    """Use all 24 orders once each. Adjacent pairs run in reverse order."""
    rng = Random(seed)
    pairs = [p for p in permutations(labels) if p<p[::-1]]
    rng.shuffle(pairs)
    order = []
    for p in pairs:
        if rng.randrange(2):
            p = p[::-1]
        order.extend([p,p[::-1]])
    assert len(set(order))==len(order)==24
    return order


def triangles(root,old):
    n = old["sections"]
    dirs,routes,origins = tri.schedule()
    np.array(dirs,dtype="u2").tofile(root/"dirs")
    np.array(routes,dtype="u2").tofile(root/"routes")
    tri.inputs(root,n,origins,old["seed"],old["integer"])
    assert all(digest(root/k)==v for k,v in old["inputs"].items())
    src = "triangle_sections.metal"
    (root/src).write_bytes((HERE/src).read_bytes()+b"\n"+(HERE/"triangle_staged.metal").read_bytes())
    P,N = tri.P,tri.N
    buf = dict(a="a",b="b",dirs="dirs",routes="routes",out=N*n*128,
               x=P*3*n*128,y=P*3*n*128,z=P*4*n*128)
    methods = tri.methods(n)
    tail = methods.pop("staged")[-1]
    methods["staged"] = [
        dict(name="differences",source=src,buffers="a b dirs x y".split(),threads=3*n*P),
        dict(name="from_sums",source=src,buffers="a b x y z".split(),threads=4*n*P),tail]
    return methods,buf,lambda name:tri.verify(root,name,n,old["integer"])


def paths(root,old):
    k,n = old["k"],old["groups_per_rotation"]
    lanes.prepare(root,k,n,old["integer"],old["seed"])
    code1,m1 = lanes.shaders(k,n)
    code2,table,m2 = tiles.groups(k,n)
    (root/"run.metal").write_bytes(code1)
    (root/"tiles.metal").write_text(code2)
    table.tofile(root/"table")
    assert all(digest(root/x)==old["inputs"][x] for x in ("ab","ref","run.metal"))
    methods = {"lane_"+label:stages for label,stages in m1.items()}
    for label,stages in m2.items():
        for stage in stages:
            stage["source"] = "tiles.metal"
        methods["tile_"+label] = stages
    buf = dict(a="ab",b="table",out=n*9**k*128)
    return methods,buf,lambda name:lanes.verify(root,name,n,k,old["integer"])


def measure(root,old,setup):
    methods,buf,verify = setup(root,old)
    order = balanced(methods,old["seed"]+503)
    if old["integer"]:
        order = order[:2]
    plan = dict(methods=methods,buffers=buf,order=order,warmups=1 if old["integer"] else 6)
    (root/"plan.json").write_text(json.dumps(plan))
    subprocess.run([str(root/"driver")],cwd=root,check=True)
    case = json.loads((root/"results.json").read_text())
    files = {s["source"] for m in methods.values() for s in m}
    files.update(x for x in buf.values() if isinstance(x,str))
    case["inputs"] = {x:digest(root/x) for x in sorted(files|{"ref"})}
    case.update({x:old[x] for x in ("k","groups_per_rotation","sections","integer","seed") if x in old})
    case["accuracy"] = {name:verify(name) for name in methods}
    if setup==triangles:
        assert len({v["sha256"] for v in case["accuracy"].values()})==1
    elif old["integer"]:
        # The first signed product can carry -0. Check every differing bit.
        baseline = np.fromfile(root/"lane_plain.bin",dtype="u4")
        case["opposite_zero_signs"] = {}
        for name in methods:
            bits = np.fromfile(root/(name+".bin"),dtype="u4")
            diff = bits!=baseline
            assert np.all((baseline[diff]&0x7fffffff)==0)
            assert np.all((bits[diff]&0x7fffffff)==0)
            case["opposite_zero_signs"][name] = int(diff.sum())
    for key in ("samples_ms","submit_ms"):
        case["median_"+key] = {name:median(seq) for name,seq in case[key].items()}
    print(setup.__name__,case.get("k",case.get("sections")),case["median_samples_ms"],flush=True)
    return case


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    args = ap.parse_args()
    if not __debug__ or args.output.exists():
        ap.error("use a new path with assertions enabled")
    files = ("path-sections.json","triangle-sections.json","path-tiles.json",
             "triangle_staged.metal","joint_kernels.py")
    hashes = {x:digest(HERE/x) for x in files}
    p,t,w = [json.loads((HERE/x).read_bytes()) for x in files[:3]]
    for rec in (p,t,w):
        assert all(digest(HERE/x)==v for x,v in rec["sources"].items())
        hashes.update(rec["sources"])
    assert p["threshold"]==t["threshold"]==lanes.LIMIT==tri.LIMIT
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        build = ["clang++","-std=c++17","-O2","-fobjc-arc","-framework","Foundation",
                 "-framework","Metal","-framework","MetalPerformanceShaders","native_runner.mm"]
        subprocess.run(build+["-o",str(root/"driver")],cwd=HERE,check=True)
        report = dict(sources=hashes,build=build,numpy=np.__version__,threshold=tri.LIMIT,
                      start=datetime.now(timezone.utc).isoformat(),
                      scope="Encoded FP32 side-four sections. All four schedules in each test share inputs.")
        report["integer"] = [measure(root,t["integer"],triangles)]
        report["integer"].extend(measure(root,c,paths) for c in p["integer"])
        report["triangles"] = [measure(root,c,triangles) for c in t["cases"]]
        report["paths"] = [measure(root,c,paths) for c in p["cases"]]
        for tag in ("integer","cases"):
            for old,new in zip(w[tag],report["integer"][1:] if tag=="integer" else report["paths"],strict=True):
                assert old["inputs"]["table"]==new["inputs"]["table"]
                assert old["inputs"]["run.metal"]==new["inputs"]["tiles.metal"]
        assert all(digest(HERE/x)==v for x,v in hashes.items())
        report["end"] = datetime.now(timezone.utc).isoformat()
        with args.output.open("x") as f:
            json.dump(report,f,sort_keys=True,indent=2)
            f.write("\n")


if __name__=="__main__":
    main()
