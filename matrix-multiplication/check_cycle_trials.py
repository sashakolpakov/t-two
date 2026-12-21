"""Replay plans, costs, input hashes and paired statistics without GPU work."""
from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys

import check_cycle_control
import check_cycle_gpu
import check_pair_faces
import cycle_trials as ct
import cycle_workspace as cw

ROOT = Path(__file__).resolve().parent/"cycle-trials"
OFFSETS = (236731,652921,891377)
MATCHES = dict(large=(("pair8","fixed3"),("pair8","s4"),("pair8","mps"),
                      ("pair4","fixed3"),("s4","fixed3"),("fixed2","fixed3")),
               small=(("cycle_hw","cycle"),("standard_hw","standard"),
                      ("cycle_hw","standard_hw"),("cycle","standard")))


def expected_files():
    yield "large",512,OFFSETS[0]+512
    yield "small",512,OFFSETS[0]+512
    yield "profile",8192,197843+8192
    for n in (4096,6144,8192):
        for offset in OFFSETS:
            yield "large",n,offset+n
    for offset in OFFSETS:
        yield "small",8192,offset+8192


def digest(s):
    return sha256(s.encode()).hexdigest()


def verify(d,cohort,n,seed):
    assert (d["n"],d["seed"],d["cohort"])==(n,seed,cohort)
    compact = cohort!="large"
    profile = cohort=="profile"
    generator = cw.make_plan if compact else ct.specification
    plan,text,stats,blocks = generator(n,cohort,seed)
    assert d["stats"]==stats
    assert d["sources"]==(cw.pins() if compact else ct.hashes())
    assert d["driver_sha256"]==digest(cw.source(profile) if compact else
                                      ct.cn.driver_source(profile))
    assert d["plan_sha256"]==digest(json.dumps(plan,sort_keys=True))
    assert d["shaders"]=={k:digest(src) for k,src in text.items()}
    assert d["buffer_bytes"]=={k:4*n*n if isinstance(x,str) else x
                               for k,x in plan["buffers"].items()}
    assert not d["metal_fast_math"] and not d["mps_allow_reduced_precision"]
    assert d["order"]==plan["order"] and d["warmups"]==plan["warmups"]==1
    assert d["integer"]==(n==512) and d["limit"]==2e-4
    expected = set(ct.COHORTS[cohort])
    assert set(d["labels"])==set(d["errors"])==expected
    for clock in ("samples_ms","submit_ms"):
        assert set(d[clock])==expected
        assert all(len(v)==len(plan["order"]) and all(math.isfinite(x) and x>0 for x in v)
                   for v in d[clock].values())
    if not profile:
        assert len(d["order"])==len(expected)
        for col in zip(*d["order"],strict=True):
            assert set(col)==expected
        adjacent = Counter((i,j) for row in d["order"] for i,j in zip(row,row[1:]))
        assert all(adjacent[i,j]==int(i!=j) for i in expected for j in expected)
        assert d["profile"] is None
    else:
        for label,parts in blocks.items():
            row = d["profile"][label]
            ms = row["times_ms"]
            assert len(ms)==2*len(parts)
            times = Counter()
            for key,x in zip(parts,ms[len(parts):],strict=True):
                times[key] += x
            assert dict(times)==row["group_ms"]
            assert sum(times.values())<=d["samples_ms"][label][0]+0.01
    for error in d["errors"].values():
        assert error["entries"]==n*n and error["passed"]
        assert 0<=error["relative_frobenius"]<d["limit"]
        assert math.isfinite(error["max_abs"]) and (n>512 or error["max_abs"]==0)
    inputs = {k:sha256() for k in "ab"}
    for key,panel in ct.panels(n,seed,n==512):
        inputs[key].update(panel)
    assert d["inputs"]=={k:h.hexdigest() for k,h in inputs.items()}
    if compact:
        # The observed pair ordering on the device. Check the two transforms
        # do no arithmetic on tile entries except the common native multiply.
        assert d["pair_positions"]==[(i&17)|((i&6)<<1)|((i&8)>>2) for i in range(32)]
        assert sorted(d["pair_positions"])==list(range(32))
        for key in ("cycle","standard"):
            hw = key+"_hw"
            assert stats[key]==stats[hw]
            a,b = (plan["methods"][x] for x in (key,hw))
            assert [dict(s,source=None) for s in a]==[dict(s,source=None) for s in b]
            assert text[hw+".metal"].startswith(ct.cn.NATIVE)
        assert check_cycle_control.verify(n)["total"]==stats["standard_hw"]["total"]
        check_cycle_gpu.audit_cycle(plan["methods"]["cycle_hw"],stats["cycle_hw"])
    else:
        assert d["pair_positions"] is None
        for key in ("pair4","pair8","fixed2","fixed3","s4","mps"):
            stat = stats[key]
            k = stat["leaf"]
            gems = [s["gemm"] for s in plan["methods"][key] if "gemm" in s]
            assert all(x[:3]==[k]*3 for x in gems)
            count = sum(x[3] for x in gems)
            assert count==stat["tiles"] and stat["products"]==k**3*count
            if key.startswith("pair"):
                t = int(key[-1])
                assert len(gems)==7+3*(1+t)
                assert [x[-1] for x in gems]==[7**(t.bit_length()-2)]*7+(
                    [t*t]+[t*t+2*t]*t)*3
                exact = check_pair_faces.shared_cost(t,k)
                assert exact["leaves"]==count and exact["total"]==stat["total"]
                assert exact["linear"]==stat["linear"]
            else:
                assert count==7**stat["depth"] and n==k<<stat["depth"]
                assert stat["total"]==count*(2*k-1)*k*k+6*(count*k*k-n*n)


def summarize(ds,candidate,reference):
    n = ds[0]["n"]
    assert len(ds)==3 and len({d["inputs"]["a"] for d in ds})==3
    stats = ds[0]["stats"]
    assert all(d["stats"]==stats for d in ds)
    a = stats[candidate]
    b = stats[reference]
    out = dict(n=n,candidate=candidate,reference=reference,
               candidate_leaf=a["leaf"],reference_leaf=b["leaf"],
               candidate_ops=a["total"],reference_ops=b["total"],
               ops_saved_pct=round(100*(1-a["total"]/b["total"]),6))
    for key,clock in (("samples_ms","gpu"),("submit_ms","wall")):
        pairs = [[(x,y) for x,y in zip(d[key][candidate],d[key][reference],strict=True)]
                 for d in ds]
        flat = sum(pairs,[])
        out["rounds"] = len(flat)
        out[clock+"_candidate_ms"] = round(median(x for x,y in flat),6)
        out[clock+"_reference_ms"] = round(median(y for x,y in flat),6)
        out[clock+"_wins"] = sum(x<y for x,y in flat)
        out[clock+"_saved_pct"] = round(100*median(1-x/y for x,y in flat),6)
        for i,row in enumerate(pairs):
            out[clock+f"_input{i+1}_pct"] = round(100*median(1-x/y for x,y in row),6)
    for key,label in (("candidate",candidate),("reference",reference)):
        out[key+"_max_error"] = max(d["errors"][label]["relative_frobenius"] for d in ds)
    return out


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--directory",type=Path,default=ROOT)
    args = ap.parse_args()
    if not __debug__:
        ap.error("enable assertions")
    check_pair_faces.check_six_labels()
    files = list(expected_files())
    assert {p.stem for p in args.directory.glob("*.json")}=={
        f"{cohort}-{n}-{seed}" for cohort,n,seed in files}
    records = {}
    for cohort,n,seed in files:
        d = json.loads((args.directory/f"{cohort}-{n}-{seed}.json").read_bytes())
        verify(d,cohort,n,seed)
        records[cohort,n,seed] = d
    assert len({(d["device"],d["os"],d["numpy"]) for d in records.values()})==1
    for n,offsets in ((512,OFFSETS[:1]),(8192,OFFSETS)):
        for off in offsets:
            assert records["large",n,n+off]["inputs"]==records["small",n,n+off]["inputs"]
    rows = []
    for cohort,n in (("small",8192),("large",4096),("large",6144),("large",8192)):
        ds = [records[cohort,n,n+off] for off in OFFSETS]
        rows.extend(summarize(ds,x,y) for x,y in MATCHES[cohort])
    writer = csv.DictWriter(sys.stdout,rows[0].keys(),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__=="__main__":
    main()
