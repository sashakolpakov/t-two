"""Verify the matched block-sparse trials and recompute their comparison."""
import argparse
import csv
from io import StringIO
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import bsr_cuda
import depths
import variants

HERE = Path(__file__).resolve().parent
RUNS = [("variants-grid", (256,512,768,896,1088,1216,1344,1408,1472), ("original","two")),
        ("variants-2048", (1024,), ("original","views","two")),
        ("variants-mid", (1152,1280,1536), ("original","two")),
        ("variants-4096", (2048,), ("two",))]


def aggregate():
    archive = json.loads((HERE/"bsr-a6000.json").read_bytes())
    assert archive["sha256"] == sha256((HERE/"bsr_cuda.py").read_bytes()).hexdigest()
    assert not archive["tf32"]
    for filename, widths, names in RUNS:
        data = json.loads((HERE/(filename+".json")).read_bytes())
        variants.audit(data)
        assert data["gpu"] == archive["device"] and data["card"] == archive["card"]
        assert tuple(data["methods"]) == names
        assert [(c["q"],c["k"],c["seed"]) for c in data["cases"]] == [
            (16,k,seed) for k in widths for seed in bsr_cuda.SEEDS]
        for k in widths:
            cases = [c for c in data["cases"] if c["k"]==k]
            assert len({tuple(c["inputs"]) for c in cases})==2
            prices = {r["method"]:r for r in depths.rows(2*k,(32,32,64,48))}
            for j, c in enumerate(cases):
                assert tuple(r["method"] for r in c["results"]) == (names[::-1] if j%2 else names)
                assert len({tuple(r["errors"]["direct"]) for r in c["results"]})==1
                for old in archive["cases"]:
                    if (k,c["seed"]) == (old["k"],old["seed"]):
                        assert c["inputs"]==old["inputs"]
                        for r in c["results"]:
                            assert old["errors"]["direct"] == r["errors"]["direct"]
                            if r["method"] in ("original","views"):
                                assert old["errors"]==r["errors"]
            methods = {name:[r for c in cases for r in c["results"] if r["method"]==name]
                       for name in names}
            if k==2048:
                # Pair the original one-level trial with its own contemporary direct calls.
                old = [c for c in archive["cases"] if c["k"]==k and c["q"]==16]
                assert [c["inputs"] for c in old]==[c["inputs"] for c in cases]
                for c in old:
                    assert c["order"]==bsr_cuda.orders(c["seed"]) and c["errors"]==c["replay"]
                    assert c["counts"]==bsr_cuda.counts(16,k)
                    c["workspace"]=c["counts"]["signed_workspace_bytes"]
                methods["original"]=old
            for name,rows in methods.items():
                source="bsr-a6000" if k==2048 and name=="original" else filename
                p = prices["signed2" if name=="two" else "signed1"]
                workspace = p["leaf_array_bytes"] if name!="views" else 4*(5*64+7*48)*k*k
                assert all(r["workspace"]==workspace for r in rows)
                record = dict(order=32*k,block=2*k,method=name,rounds=len(rows)*8,
                              ops_saved_pct=p["saved_pct"],workspace_bytes=workspace,source=source+".json")
                for key in ("gpu","wall"):
                    times = [tuple(zip(r[key+"_ms"]["direct"],r[key+"_ms"]["signed"],strict=True))
                             for r in rows]
                    direct, candidate, pct, wins = variants.summary(rows,key+"_ms")
                    for label,val in zip(("direct_ms","candidate_ms","saved_pct","wins"),
                                         (direct,candidate,pct,wins),strict=True):
                        record[key+"_"+label]=val
                    for c,t in zip(cases,times,strict=True):
                        record[f"{key}_{c['seed']}_pct"]=round(median(100*(1-b/a) for a,b in t),5)
                for method in ("direct","signed"):
                    record[method+"_max_relative"] = max(r["errors"][method][0] for r in rows)
                yield record


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    rows=sorted(aggregate(),key=lambda r:(r["block"],variants.VARIANTS.index(r["method"])))
    out=StringIO()
    writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path=HERE/"variants.csv"
    if args.write:
        path.write_bytes(out.getvalue().encode())
    assert path.read_bytes()==out.getvalue().encode()
