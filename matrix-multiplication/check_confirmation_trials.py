"""Reconstruct the fresh-pair protocol and compare both frozen Metal kernels."""
from collections import Counter
from hashlib import sha256
from statistics import median
from unittest.mock import patch
import csv
import json
import math
import sys

import confirmation_trials as trial
import check_direct_trials as prior

checks = prior.checks
N = trial.N


def verify(seed,reference):
    d = json.loads((trial.ROOT/f"confirmation-{N}-{seed}.json").read_text())
    trial.validate(d,seed)
    plan,text,stats,_ = trial.specification(N,"confirmation",seed)
    digest = checks.cq.cb.prior.digest
    assert d["plan_sha256"]==digest(json.dumps(plan,sort_keys=True))
    assert d["stats"]==stats and d["order"]==plan["order"]
    assert d["warmup_order"]==sorted(trial.LABELS) and d["warmups"]==1
    assert Counter(map(tuple,d["order"]))=={trial.LABELS:4,trial.LABELS[::-1]:4}
    sizes = dict(plan["buffers"],a=N*N*4,b=N*N*4)
    checks.hardware(d,sizes,N)
    with patch.object(checks.cq,"LABELS",trial.LABELS),patch.dict(checks.cq.FAMILY,d2="cyclic",hs2="standard"):
        checks.cq.outcomes(d,N)
    prior.audit_maps(N,text["d2.metal"],plan["methods"]["d2"],sizes,stats["d2"],True)
    prior.audit_half(N,plan["methods"]["hs2"],sizes)
    for label in trial.LABELS:
        key = label+".metal"
        assert d["shaders"][key]==digest(text[key])==reference["shaders"][key]
        assert stats[label]==reference["stats"][label]
        for clock in ("samples_ms","submit_ms"):
            times = d[clock][label]
            assert len(times)==8 and all(math.isfinite(v) and v>0 for v in times)
    hashes = {key:sha256() for key in "ab"}
    for key,panel in trial.ct.panels(N,seed,False):
        hashes[key].update(panel)
    assert d["inputs"]=={k:h.hexdigest() for k,h in hashes.items()}
    return d


def summarize(ds):
    row = dict(seed=ds[0]["seed"] if len(ds)==1 else "pooled",rounds=8*len(ds))
    for key,name in (("samples_ms","gpu"),("submit_ms","wall")):
        pairs = [pair for d in ds for pair in zip(d[key]["d2"],d[key]["hs2"],strict=True)]
        row[name+"_d2_ms"] = round(median(a for a,b in pairs),6)
        row[name+"_hs2_ms"] = round(median(b for a,b in pairs),6)
        row[name+"_saved_pct"] = round(100*median(1-a/b for a,b in pairs),6)
        row[name+"_wins"] = sum(a<b for a,b in pairs)
    for label in trial.LABELS:
        row[label+"_max_relative_error"] = max(d["errors"][label]["relative_frobenius"] for d in ds)
    row["peak_vm_level"] = max(v for d in ds for _,v in d["vm_samples"])
    return row


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable checks")
    older = [json.loads(p.read_text()) for p in (trial.h.ROOT/"half-trials").glob("half-10240-*.json")]
    assert len(older)==3
    records = [verify(seed,older[0]) for seed in trial.SEEDS]
    for key in "ab":
        assert len({d["inputs"][key] for d in older+records})==6
    rows = [summarize([d]) for d in records]+[summarize(records)]
    out = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
