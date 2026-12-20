"""Whole-tile alternative to the 16-lane comparison. Match every input byte."""
import argparse
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from path_sections import HERE, LIMIT, address, digest, prepare, verify


def groups(k,n):
    m,t,u = 3**k,min(n,64 if k==1 else 16),2**k
    assert n%t==0
    code = f"#define G {m}\n#define T {t}\n#define MAX_TERMS {u}\n"
    code += (HERE/"path_tiles.metal").read_text()
    table = np.zeros((m,m,u,4),dtype="i2")
    methods = {"plain":[],"mixed":[]}
    for idx,rot in enumerate(product(range(3),repeat=k)):
        counts = [0]*m
        for word in product(range(4),repeat=k):
            (a,x),(b,y),(g,z) = [address(rot,word,i) for i in range(3)]
            table[idx,g,counts[g]] = (a,b,x*y,z)
            counts[g] += 1
        assert min(counts)==1 and max(counts)==u
        for label,stages in methods.items():
            stages.append(dict(source="run.metal",name=label,buffers=["a","b","out"],
                               params=[idx*16*m*n,idx*m*u],threads=256*(n//t)))
    return code,table,methods


def run(root,old):
    k,n = old["k"],old["groups_per_rotation"]
    integer,seed = old["integer"],old["seed"]
    prepare(root,k,n,integer,seed)
    for path in ("ab","ref"):
        if digest(root/path)!=old["inputs"][path]:
            raise ArithmeticError(("mismatch",k,n,path))
    code,table,methods = groups(k,n)
    (root/"run.metal").write_text(code)
    table.tofile(root/"table")
    plan = dict(methods=methods,buffers=dict(a="ab",b="table",out=n*9**k*128),
                order=old["order"],warmups=old["warmups"])
    (root/"plan.json").write_text(json.dumps(plan))
    subprocess.run([str(root/"driver")],cwd=root,check=True)
    case = json.loads((root/"results.json").read_bytes())
    case.update(k=k,groups_per_rotation=n,seed=seed,integer=integer,
                inputs={p:digest(root/p) for p in ("ab","ref","table","run.metal")},
                accuracy={name:verify(root,name,n,k,integer) for name in methods})
    for key in ("samples_ms","submit_ms"):
        case["median_"+key] = {name:median(seq) for name,seq in case[key].items()}
    print(k,n,case["median_samples_ms"],flush=True)
    return case


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    args = ap.parse_args()
    if not __debug__:
        ap.error("enable assertions")
    old = json.loads((HERE/"path-sections.json").read_bytes())
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        hashes = {**old["sources"],**{p:digest(HERE/p) for p in
                  ("path-sections.json","path_tiles.py","path_tiles.metal")}}
        assert all(digest(HERE/p)==v for p,v in hashes.items())
        build = ["clang++","-std=c++17","-O2","-fobjc-arc","-framework","Foundation",
                 "-framework","Metal","-framework","MetalPerformanceShaders","native_runner.mm"]
        subprocess.run(build+["-o",str(root/"driver")],cwd=HERE,check=True)
        report = dict(sources=hashes,build=build,numpy=np.__version__,threshold=LIMIT,
                      start=datetime.now(timezone.utc).isoformat(),
                      scope="Side-four encoded paths, balanced rotations, FP32, full tile")
        for kind in ("integer","cases"):
            report[kind] = [run(root,c) for c in old[kind]]
        assert all(digest(HERE/p)==v for p,v in hashes.items())
        report["end"] = datetime.now(timezone.utc).isoformat()
        with args.output.open("x") as f:
            json.dump(report,f,sort_keys=True,indent=2)
            f.write("\n")


if __name__=="__main__":
    main()
