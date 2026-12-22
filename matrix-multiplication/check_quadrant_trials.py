"""Rebuild quadrant plans and verify records before emitting paired timings."""
from collections import Counter
from hashlib import sha256
import csv
import json
import math
import sys
from unittest.mock import patch

import check_strip_trials as checks
import quadrant_trials as q


def verify(n,seed):
    d = json.loads((q.ROOT/"quadrant-trials"/f"quadrant-{n}-{seed}.json").read_text())
    assert (d["n"],d["seed"],d["cohort"])==(n,seed,"quadrant")
    q.verify(d)
    plan,text,stats,_ = q.specification(n,"quadrant",seed)
    digest = checks.cq.cb.prior.digest
    assert d["plan_sha256"]==digest(json.dumps(plan,sort_keys=True))
    assert d["shaders"]=={name:digest(src) for name,src in text.items()}
    assert d["stats"]==stats and d["order"]==plan["order"]
    assert all(Counter(col)==Counter({k:2 for k in q.LABELS}) for col in zip(*d["order"]))
    sizes = dict(plan["buffers"],a=4*n*n,b=4*n*n)
    checks.hardware(d,sizes,n)
    with patch.object(checks.cq,"LABELS",q.LABELS),patch.dict(checks.cq.FAMILY,q2="cyclic"):
        checks.cq.outcomes(d,n)
    for clock in ("samples_ms","submit_ms"):
        for k in q.LABELS:
            values = d[clock][k]
            assert len(values)==8 and all(math.isfinite(v) and v>0 for v in values)
    inputs = {k:sha256() for k in "ab"}
    for key,panel in q.ct.panels(n,seed,n==1280):
        inputs[key].update(panel)
    assert d["inputs"]=={k:v.hexdigest() for k,v in inputs.items()}
    k = n//20
    r = k//2
    steps = plan["methods"]["q2"]
    assert [(s["name"],s["params"][0]) for s in steps if "params" in s]==[
        ("front0",0),("front1",0),("finish",0),("front1",r),("finish",r),
        ("front0",r*n),("finish",r*n+r),("front1",0),("finish",r*n)]
    s = stats["q2"]
    old = json.loads((q.ROOT/"strip-trials"/f"strip-{n}-{seed}.json").read_text())
    base = old["stats"]["c2"]
    assert s["total"]-s["extra_ops"]==base["total"]-base["extra_ops"]
    assert s["extra_ops"]==k*k*(7237+6738+809)
    return d


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable checks")
    rows = []
    for n,offsets in q.st.ORDERS.items():
        ds = [verify(n,n+i) for i in offsets]
        for ref in q.LABELS[:-1]:
            row = checks.cq.cb.summarize(ds,"q2",ref)
            if n==1280:
                row["distribution"] = "ternary"
            rows.append(row)
    out = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
