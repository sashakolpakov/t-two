"""Rebuild direct plans and verify records before emitting paired timings."""
from collections import Counter
from hashlib import sha256
import csv
import json
import math
import sys
import re
from unittest.mock import patch

import check_strip_trials as checks
import direct_trials
import half_trials
import held_input


def audit_maps(n,src,steps,sizes,stats,half):
    """Check every map offset and the lifetime of the two cuts inside out."""
    k = n//20
    area = k*k
    leaf_bytes = max(144*4*area,2*49*(n//8)**2 if half and n==10240 else 0)
    assert sizes==dict(a=4*n*n,b=4*n*n,out=4*n*n,tmp0=487*4*area,
                       tmp1=leaf_bytes,tmp2=leaf_bytes)
    bodies = dict(re.findall(r"kernel void (front[01]|map[01]_\d+|adj\d+|finish)\([^{}]*\)\s*\{([^{}]*)\}",src))
    assert len(bodies)==90
    steps = iter(steps)
    words = gates = 0
    def refs(name,ptr,index):
        nonlocal words
        body = bodies[name]
        items = re.findall(rf"\b{ptr}\[{index}\+(\d+)u\](\+=)?",body)
        assert len(items)==len(re.findall(rf"\b{ptr}\s*\[",body))
        words += sum(1+bool(plus) for _,plus in items)
        return [(int(off),bool(plus)) for off,plus in items]
    raw = {(i*n+j)*k for i in range(20) for j in range(20)}
    def plain(name,ptr,index):
        items = refs(name,ptr,index)
        assert all(not plus for _,plus in items)
        assert len(set(items))==len(items)
        return {off for off,_ in items}
    cuts = [set(range((144+127*s)*area,(271+127*s)*area,area)) for s in (0,1)]
    def block(count):
        return set(range(0,count*area,area))
    for side in (0,1):
        name = f"front{side}"
        checks.dispatch(next(steps),name,["ab"[side],"out"],area)
        assert plain(name,"x","j")==raw
        assert plain(name,"y","i")==cuts[side]
        gates += bodies[name].count("float w")
    written = set()
    for j,count in enumerate(stats["batches"]):
        assert 0<count<=144
        for side in (0,1):
            name = f"map{side}_{j}"
            assert plain(name,"x","j")<=raw
            used = plain(name,"cut","i")
            assert used<=cuts[side]
            buffers = ["ab"[side]]+(["out"] if used else [])+[f"tmp{1+side}"]
            checks.dispatch(next(steps),name,buffers,area)
            assert plain(name,"y","i")==block(count)
            gates += bodies[name].count("float w")
        checks.dispatch(next(steps),"leaf",["tmp1","tmp2","out"],count*area//32)
        name = f"adj{j}"
        checks.dispatch(next(steps),name,["out","tmp0"],area)
        assert plain(name,"x","i")==block(count)
        for offset,plus in refs(name,"y","j"):
            assert plus==(offset in written)
            written.add(offset)
    assert gates==stats["input_gates"]==22165
    assert written==block(487)==plain("finish","x","i")
    assert plain("finish","y","j")==raw
    checks.dispatch(next(steps),"finish",["tmp0","out"],area)
    assert next(steps,None) is None
    assert words*area==stats["map_words"]==23000*area
    assert len(stats["batches"])==29 and sum(stats["batches"])==3990


def audit_half(n,steps,sizes):
    if n==1280:
        return checks.controls(n,"rs2",steps,sizes)
    k = n//8
    r = k//2
    table = iter(steps)
    for j in range(7):
        checks.dispatch(next(table),f"pack_y_{j}",["b","tmp0"],k*k//2)
        for offset in (0,r*n//2):
            checks.dispatch(next(table),f"pack_x_{j}",["a","tmp1"],r*k//2,[offset])
            checks.dispatch(next(table),"leaf",["tmp1","tmp0","tmp2"],49*r*k//32)
            checks.dispatch(next(table),f"scatter_{j}",["tmp2","out"],r*k//2,[offset])
    assert next(table,None) is None


def verify(n,seed,half=False):
    q = half_trials if half else direct_trials
    cohort = "half" if half else "direct"
    d = json.loads((q.ROOT/f"{cohort}-trials"/f"{cohort}-{n}-{seed}.json").read_text())
    assert (d["n"],d["seed"],d["cohort"])==(n,seed,cohort)
    q.verify(d)
    plan,text,stats,_ = q.specification(n,cohort,seed)
    assert d["warmups"]==1 and d["warmup_order"]==sorted(q.LABELS)
    assert d["labels"]==list(q.LABELS)
    neighbors = Counter((a,b) for row in d["order"] for a,b in zip(row,row[1:]))
    assert all(neighbors[a,b]==2*(a!=b) for a in q.LABELS for b in q.LABELS)
    digest = checks.cq.cb.prior.digest
    assert d["plan_sha256"]==digest(json.dumps(plan,sort_keys=True))
    assert d["shaders"]=={name:digest(src) for name,src in text.items()}
    assert d["stats"]==stats and d["order"]==plan["order"]
    assert all(Counter(col)==Counter({k:2 for k in q.LABELS}) for col in zip(*d["order"]))
    sizes = dict(plan["buffers"],a=4*n*n,b=4*n*n)
    checks.hardware(d,sizes,n)
    with patch.object(checks.cq,"LABELS",q.LABELS),patch.dict(checks.cq.FAMILY,d2="cyclic",d4="cyclic",hs2="standard",hs4="standard"):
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
    if half:
        for stem in ("hs","d"):
            assert text[stem+"2.metal"].replace("#pragma unroll 2","#pragma unroll 4")==text[stem+"4.metal"]
            assert stats[stem+"2"]==stats[stem+"4"]
        for key in ("hs2","hs4"):
            audit_half(n,plan["methods"][key],sizes)
    else:
        for key in q.LABELS[:-1]:
            checks.controls(n,key,plan["methods"][key],sizes)
    for key in q.LABELS:
        if key.startswith("d"):
            audit_maps(n,text[key+".metal"],plan["methods"][key],sizes,stats[key],half)
    s = stats["d2"]
    old = json.loads((q.ROOT/"strip-trials"/f"strip-{n}-{seed}.json").read_text())
    base = old["stats"]["c2"]
    assert s["total"]-s["extra_ops"]==base["total"]-base["extra_ops"]
    assert s["extra_ops"]==k*k*5000
    return d


def held(ds):
    pooled = []
    for i,d in enumerate(ds):
        training = ds[:i]+ds[i+1:]
        a = held_input.choose(training,("d2","d4"))
        b = held_input.choose(training,("hs2","hs4"))
        pairs = [dict(gpu=(x,y),wall=(u,v)) for x,y,u,v in zip(
            d["samples_ms"][a],d["samples_ms"][b],d["submit_ms"][a],d["submit_ms"][b],strict=True)]
        yield dict(seed=d["seed"],candidate=a,reference=b,**held_input.summary(pairs))
        pooled.extend(pairs)
    yield dict(seed="pooled",candidate="",reference="",**held_input.summary(pooled))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable checks")
    if sys.argv[1:] not in ([],["--half"],["--held"]):
        raise SystemExit("use --half or --held for the two-strip experiment")
    half = len(sys.argv)>1
    rows = []
    for n,offsets in direct_trials.st.ORDERS.items():
        ds = [verify(n,n+i,half) for i in offsets]
        if "--held" in sys.argv:
            if n==10240:
                rows.extend(held(ds))
            continue
        for candidate in (("d2","d4") if half else ("d2",)):
            for ref in (("hs2","hs4") if half else direct_trials.LABELS[:-1]):
                row = checks.cq.cb.summarize(ds,candidate,ref)
                if n==1280:
                    row["distribution"] = "ternary"
                rows.append(row)
    out = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
