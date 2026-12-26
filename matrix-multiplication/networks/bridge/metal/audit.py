"""Verify M5 input and replay records and reproduce the paired GPU and wall summaries."""
import argparse
import csv
import io
from math import isfinite
from pathlib import Path
from statistics import median
import json
import plans as p


def pins():
    paths=[p.HERE/"measure.py", Path(p.__file__),Path(p.bsr.__file__),
           p.MM/"native_runner.mm",p.MM/"deferred_validation.py"]
    return {f.name:p.digest(f.read_bytes()) for f in paths} | {
        "generated.mm":p.digest(p.driver_source().encode())}


def verify(data, regenerate):
    checked=pins()
    wide=data["cycle"]==[2048] and not data["dense"]
    if wide:
        checked["wide.py"]=p.digest((p.HERE/"wide.py").read_bytes())
    else:
        assert set(data["cycle"])<=set(p.CYCLE) and set(data["dense"])<=set(p.DENSE)
    assert data["source_sha256"]==checked and data["build"]==p.BUILD
    assert data["device"]=="Apple M5" and data["start"]<data["end"] and data["tolerance"]==p.LIMIT
    expected={(q,w,seed,*pair) for q,widths in ((16,data["cycle"]),(1,data["dense"]))
              for w in widths for seed in p.SEEDS for pair in (p.PAIRS if q==16 else p.PAIRS[:1])}
    inputs={}
    outputs={}
    groups={}
    for row in data["cases"]:
        q,w,seed,control,candidate=[row[k] for k in ("q","width","seed","control","candidate")]
        pair=(control,candidate)
        expected.remove((q,w,seed,*pair))
        groups.setdefault((q,w,*pair),[]).append(row)
        schedule,source,sizes=p.plan(q,w,seed,pair)
        assert row["plan_sha256"]==p.digest(p.payload(schedule))
        assert row["metal_sha256"]==p.digest(source.encode())
        raw=row["native"]
        assert row["free_pct_before"]>=(55 if wide else 25)
        assert sum(sizes.values())<=(7168 if wide else 2112)*p.MIB
        assert sum(sizes.values())<raw["recommended_max_working_set_bytes"]
        assert raw["device"]==data["device"] and raw["measured_end_unix"]>raw["measured_start_unix"]
        assert raw["buffer_bytes"]==sizes and raw["warmups"]==2 and raw["warmup_order"]==sorted(pair)
        assert not raw["metal_fast_math"] and not raw["mps_allow_reduced_precision"]
        assert row["order"]==schedule["order"] and row["n"]==q*w
        assert sum(r[0]==control for r in row["order"])==4
        assert all(a==b[::-1] for a,b in zip(row["order"][::2],row["order"][1::2],strict=True))
        a,b,c,groups_by_pass=p.geometry(q,seed)
        paths=sum(groups_by_pass,[])
        assert sorted(paths)==sorted((i,j,c.index((r,s))) for i,(r,h) in enumerate(a)
                                     for j,(t,s) in enumerate(b) if h==t)
        assert row["entries"]==len(c)*w*w
        key=q,w,seed
        if key not in inputs and regenerate:
            import numpy as np
            rng=np.random.default_rng(seed)
            inputs[key]={m:p.digest(rng.standard_normal((n,w,w),dtype="f4"))
                         for m,n in (("a",len(a)),("b",len(b)))}
        assert set(row["inputs"])=={"a","b"} and row["inputs"]==inputs.setdefault(key,row["inputs"])
        assert all(len(bytes.fromhex(v))==32 for v in row["inputs"].values())
        assert set(row["counts"])==set(row["errors"])==set(raw["warmup_hashes"])==set(pair)
        for m in pair:
            counts=row["counts"][m]
            assert counts==p.counts(q,w)[m]
            # Count every scalar dot, inter-path sum, and map from the actual leaf shapes.
            gemms=[s for s in schedule["methods"][m] if "gemm" in s]
            u=w if m=="direct" else w//2
            rank=1 if m=="direct" else 7
            assert len(gemms)==len(paths) and all(s["gemm"]==[u,u,u,rank] for s in gemms)
            assert counts["products"]==len(paths)*rank*u**3
            adds=len(paths)*rank*u*u*(u-1)
            adds+=sum(s["add"] for s in gemms)*rank*u*u
            if m=="shared":
                adds+=(5*(len(a)+len(b))+8*len(c))*u*u
            elif m=="independent":
                adds+=18*len(paths)*u*u+(len(paths)-len(c))*w*w
            assert counts["additions"]==adds and counts["ops"]==adds+counts["products"]
            err=row["errors"][m]
            assert 0<=err["relative_frobenius"]<p.LIMIT and 0<=err["max_absolute"]<float("inf")
            assert err["sha256"]==raw["warmup_hashes"][m] and len(bytes.fromhex(err["sha256"]))==32
            assert err==outputs.setdefault((*key,m),err)
        for label in ("gpu_ms","wall_ms"):
            assert set(row[label])==set(pair)
            for values in row[label].values():
                assert len(values)==8 and all(isfinite(x) and x>0 for x in values)
    assert not expected
    return groups


def check_cuda(data):
    """Match every MPS multiplication to the equivalent CUDA batch slot."""
    import importlib.util
    path=p.HERE.parent/"cuda"/"schedule.py"
    spec=importlib.util.spec_from_file_location("bridge_cuda_schedule",path)
    cuda=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cuda)
    for r in data["cases"]:
        q,w,seed=r["q"],r["width"],r["seed"]
        pair=r["control"],r["candidate"]
        metal,_,_=p.plan(q,w,seed,pair)
        assert metal["order"]==cuda.orders(seed,pair)
        for m in pair:
            model=cuda.plan(q,w,seed,m)
            assert cuda.counts(model)==r["counts"][m]
            expected=[(slot,group["add"]) for group in model["passes"] for slot in group["slots"]]
            actual=[]
            for step in metal["methods"][m]:
                if "gemm" in step:
                    u,_,_,rank=step["gemm"]
                    stride=4*rank*u*u
                    assert all(offset%stride==0 for offset in step["offsets"])
                    actual.append((tuple(offset//stride for offset in step["offsets"]),step["add"]))
            assert expected==actual


def summarize(key,rows):
    q,w,control,candidate=key
    assert {r["seed"] for r in rows}==set(p.SEEDS)
    line=dict(q=q,width=w,n=q*w,control=control,candidate=candidate,rounds=8*len(rows))
    a,b=[p.counts(q,w)[m] for m in (control,candidate)]
    for field in ("ops","products"):
        line["control_"+field]=a[field]
        line["candidate_"+field]=b[field]
        line[field+"_saved_pct"]=round(100*(a[field]-b[field])/a[field],6)
    line.update(control_workspace=a["workspace_bytes"],candidate_workspace=b["workspace_bytes"])
    for clock in ("gpu","wall"):
        pairs=[(x,y) for r in rows for x,y in zip(r[clock+"_ms"][control],
                                                 r[clock+"_ms"][candidate],strict=True)]
        line[clock+"_control_ms"]=round(median(x for x,y in pairs),6)
        line[clock+"_candidate_ms"]=round(median(y for x,y in pairs),6)
        line[clock+"_saved_pct"]=round(100*median(1-y/x for x,y in pairs),6)
        line[clock+"_wins"]=sum(y<x for x,y in pairs)
    for role,name in (("control",control),("candidate",candidate)):
        line[role+"_max_relative"]=max(r["errors"][name]["relative_frobenius"] for r in rows)
    return line


def rows(report,regenerate=False):
    data=json.loads(report.read_bytes())
    groups=verify(data,regenerate)
    return [summarize(k,groups[k]) for k in sorted(groups)]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report",type=Path,default=p.HERE/"m5.json")
    parser.add_argument("--cuda-schedule",action="store_true",help="compare logical slots with CUDA")
    parser.add_argument("--inputs",action="store_true",help="recreate each NumPy FP32 stream")
    parser.add_argument("--write",type=Path,help="new CSV path")
    args=parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions")
    table=rows(args.report,args.inputs)
    if args.cuda_schedule:
        check_cuda(json.loads(args.report.read_bytes()))
    text=io.StringIO()
    out=csv.DictWriter(text,fieldnames=list(table[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(table)
    if args.write:
        with args.write.open("x") as stream:
            stream.write(text.getvalue())
    elif args.report.resolve() in (p.HERE/"m5.json",p.HERE/"m5-wide.json"):
        csv_name="summary-wide.csv" if args.report.name=="m5-wide.json" else "summary.csv"
        assert text.getvalue().encode()==(p.HERE/csv_name).read_bytes()
    print(text.getvalue(),end="")
