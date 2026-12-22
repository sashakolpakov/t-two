"""Regenerate scaled sources and report stage times and paired savings."""
import hashlib
from itertools import permutations
import json
import math
from contextlib import chdir
from pathlib import Path
import shutil
from statistics import median
from tempfile import TemporaryDirectory

from cuda_schedule import export
from cuda_scale import scale
import cuda_large

root=Path(__file__).resolve().parent
data=root/"cuda-scaling"


def profile():
    p=json.loads(Path("plan.json").read_text())
    records=json.loads((data/"profile.json").read_text())
    for name,steps in p["methods"].items():
        src=Path(name+".cu").read_text()
        traffic=mults=0
        for s in steps:
            if "gemm" in s:
                b,m,k=s["gemm"]
                mults+=b*m*k*k
            else:
                body=src.split("void "+s["name"]+"(")[1].split("}")[0]
                traffic+=4*s["threads"]*(body.count("[")+body.count("]+="))
        rec=records[name]
        rows=rec["rows_ms"]
        assert len(rows)==7 and all(len(row)==len(steps) for row in rows)
        assert sorted(sum(rec["groups"].values(),[]))==list(range(len(steps)))
        print(name,mults,"multiplications",traffic,"map bytes")
        for group,ids in rec["groups"].items():
            assert all(steps[i]["name"].startswith(group) for i in ids)
            print(group,median(sum(row[i] for i in ids) for row in rows))


def report(n,seed):
    if n==cuda_large.N:
        cuda_large.prepare()
    else:
        scale(n)
    record=json.loads((data/f"n{n}-{seed}.json").read_text())
    assert record["n"]==n and record["seed"]==seed and record["tf32"] is False
    assert set(record["sources"])=={"cuda_trials.py","plan.json","d2.cu","hs2.cu"}
    for path,digest in record["sources"].items():
        assert hashlib.sha256((Path(str(n))/path).read_bytes()).hexdigest()==digest
    keys=("d2","hs2","cublas")
    assert sorted(map(tuple,record["order"]))==sorted(permutations(keys))
    assert all(0<=record["relative_frobenius"][k]<2e-4 for k in keys)
    print(n,record["relative_frobenius"])
    for field in ("samples_ms","wall_ms"):
        t=record[field]
        assert all(len(t[k])==6 and all(math.isfinite(x) and x>0 for x in t[k]) for k in keys)
        print(field,[round(median(t[k]),3) for k in keys])
        for k in keys[1:]:
            ratios=[1-x/y for x,y in zip(t["d2"],t[k])]
            print(k,100*median(ratios),sum(r>0 for r in ratios))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    with TemporaryDirectory() as tmp:
        export(Path(tmp))
        shutil.copy(root/"cuda_trials.py",tmp)
        with chdir(tmp):
            scale(10240)
            for f in ("plan.json","d2.cu","hs2.cu","cuda_trials.py"):
                assert Path(f).read_bytes()==(Path("10240")/f).read_bytes()
            profile()
            screen=json.loads((data/"screen.json").read_text())
            assert len(screen)==16
            for name in ("d2","hs2"):
                choices=[r for r in screen if r["name"]==name]
                assert {(tuple(r["flags"]),r["block"]) for r in choices}=={
                    (flags,b) for flags in ((),("--restrict",)) for b in (32,64,128,256)}
                assert all(len(r["ms"])==7 and min(r["ms"])>0 for r in choices)
                print(name,"minimum map median",min(median(r["ms"]) for r in choices))
            for n,seed in ((20480,20261222),(20480,20261223),(30720,20261222),(30720,20261226),(40960,20261225)):
                report(n,seed)
