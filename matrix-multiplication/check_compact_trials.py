"""Replay the smaller-pool trials and verify bitwise agreement by warmup hash."""
from argparse import ArgumentParser
from datetime import datetime
from itertools import product
from pathlib import Path
from statistics import median
import csv
import json
import math
import sys

import check_compact_wide as addresses
import check_wide_trials as baseline
import compact_trials as trial

HERE = Path(__file__).resolve().parent
LABEL = "wide_reg"


def compare(root,n,offset):
    cohort = trial.wt.CHOICES[n]
    seed = n+offset
    name = f"{cohort}-{n}-{seed}.json"
    old = json.loads((baseline.ROOT/name).read_bytes())
    cur = json.loads((root/name).read_bytes())
    # The archived run fixes inputs, outputs, clocks' definitions, controls
    # and order. Only the two lift shaders and the shared pool are different.
    baseline.verify(old,n,seed)
    for key in ("device","os","n","cohort","seed","inputs","driver_sha256","build",
                "threads_per_threadgroup","numpy","integer","limit","pair_positions",
                "metal_fast_math","mps_allow_reduced_precision","labels","stats",
                "order","warmups","warmup_order","profile"):
        assert old[key]==cur[key],key
    plan,text,stats,_ = trial.specification(n,cohort,seed)
    assert cur["stats"]==stats and cur["order"]==plan["order"]
    assert cur["sources"]==trial.pins()
    digest = baseline.cp.digest
    assert cur["plan_sha256"]==digest(json.dumps(plan,sort_keys=True))
    assert cur["shaders"]=={p:digest(src) for p,src in text.items()}
    assert {p for p,h in old["shaders"].items() if cur["shaders"][p]!=h}=={
        "wide.metal","wide_reg.metal"}
    assert cur["buffer_bytes"]=={name:4*n*n if type(x)==str else x
                                  for name,x in plan["buffers"].items()}
    total = sum(cur["buffer_bytes"].values())
    assert total<=cur["recommended_max_working_set_bytes"]
    assert cur["free_pct_before"]>=(50 if n>=2000 else 25)
    assert cur["errors"].keys()==old["errors"].keys()
    for name,e in cur["errors"].items():
        assert e["passed"] and e["entries"]==n*n
        assert e["sha256"]==old["errors"][name]["sha256"]
        assert 0<=e["relative_frobenius"]<cur["limit"] and math.isfinite(e["max_abs"])
    for clock in ("samples_ms","submit_ms"):
        assert cur[clock].keys()==old[clock].keys()
        for xs in cur[clock].values():
            assert len(xs)==len(plan["order"])
            assert all(math.isfinite(x) and x>0 for x in xs)
    start,end = (datetime.fromisoformat(cur[key]).timestamp() for key in ("start","end"))
    samples = cur["vm_samples"]
    assert samples[0][0]<=start<end<=samples[-1][0] and samples[0][1]==1
    gaps = [b[0]-a[0] for a,b in zip(samples,samples[1:])]
    assert min(gaps)>0
    levels = [p for t,p in samples if start<=t<=end]
    assert levels and all(v in (1,2,4) for v in levels)
    return cur,dict(order=n,seed=seed,shared_MiB=total/2**20,
                    matching_outputs=len(cur["errors"]),driver_samples=len(levels),
                    peak_level=max(levels),max_gap_s=round(max(gaps),3))


def report(data,row):
    def clock(key,ref):
        x,y = (data[key][m] for m in (LABEL,ref))
        return [round(median(x),4),round(median(y),4),
                round(100*median([1-a/b for a,b in zip(x,y,strict=True)]),5),
                sum(a<b for a,b in zip(x,y,strict=True))]
    for ref in data["labels"]:
        if ref==LABEL:
            continue
        entry = dict(row,reference=ref)
        for heading,key in (("gpu","samples_ms"),("wall","submit_ms")):
            fields = [heading+"_"+s for s in ("ms","ref_ms","saved_pct","wins")]
            entry.update(zip(fields,clock(key,ref),strict=True))
        yield entry


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--directory",type=Path,default=HERE/"compact-trials")
    root = ap.parse_args().directory
    for d,k,reg in product((9,10),(64,512),(True,False)):
        addresses.verify(d,k,reg)
    for n in (9216,10240):
        # Include controls when checking the shared allocation even if a
        # runtime memory check delayed a new observation at this size.
        plan,text,stats,_ = trial.specification(n,"wide",n+193813)
        ref,source,prior,_ = trial.wt.specification(n,"wide",n+193813)
        assert stats==prior and plan["order"]==ref["order"]
        for label in trial.wt.CONTROLS:
            assert text.get(label+".metal")==source.get(label+".metal")
            assert plan["methods"][label]==ref["methods"][label]
            for stage in plan["methods"][label]:
                assert all(b in plan["buffers"] for b in stage["buffers"])
        for label in trial.wt.COHORTS["wide"]:
            _,steps,space,_ = trial.method(n,label)
            # Buffer reuse must be injective within a method, preserve
            # the external base pointers and fit each internal array.
            rename = {}
            for stage,bound in zip(steps,plan["methods"][label],strict=True):
                for buf,actual in zip(stage["buffers"],bound["buffers"],strict=True):
                    if buf in space:
                        assert actual.startswith("tmp")
                        assert rename.setdefault(buf,actual)==actual
                        assert space[buf]<=plan["buffers"][actual]
                    else:
                        assert actual==buf and buf in ("a","b","out")
            assert rename.keys()==space.keys() and len(set(rename.values()))==len(space)
    cases = [(n,193813) for n in (1152,1280,9216,10240)]
    assert {p.name for p in root.glob("*.json")}=={
        f"{trial.wt.CHOICES[n]}-{n}-{n+offset}.json" for n,offset in cases}
    rows = []
    for n,offset in cases:
        rows.extend(report(*compare(root,n,offset)))
    writer = csv.DictWriter(sys.stdout,fieldnames=rows[0].keys(),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__=="__main__":
    main()
