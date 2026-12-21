"""Audit the two generated schedules, input and timing records, and print CSV."""
from collections import Counter
import csv
from hashlib import sha256
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys

import check_cycle_control
import cycle_bound
import cycle_gpu as gpu

ROOT = Path(__file__).resolve().parent/"cycle-gpu"


def digest(s):
    return sha256(s.encode()).hexdigest()


def audit_cycle(stages, row):
    t, binary = row["t"], row["binary"]
    m, d, k = t+2, t+1, row["leaf"]*(1+binary)
    # Check the Metal liveness predicate on the four value classes against
    # the omission sets derived from the bit triples, independently of AXES.
    edges = [cycle_bound.omissions(code) for code in cycle_bound.CODES]
    live = 0
    for p in product(range(4),repeat=6):
        active = True
        for s in range(3):
            hits = {i for i,x in enumerate(p) if x==s}
            own = {2*s,2*s+1}
            ok = len(hits&own)<=1 and len(hits-own)<=1
            assert ok == any(hits.issubset(e[s]) for e in edges)
            active &= ok
        live += active*(t-1)**p.count(3)
    assert row["live"]==live
    assert row["tiles"]==live*(7 if binary else 1)
    assert row["products"]==row["tiles"]*512
    assert row["ideal"] == (cycle_bound.cycle(t,k)[0]-k*k*live*(2*k-1)
                            +row["tiles"]*960+binary*(6*t**4*256+12*64*live))
    # Every group visits all (p4,p5) once. A round is a permutation on
    # the columns, so each running sum has exactly one writer.
    assert m%2==0
    for r in range(m):
        assert sorted((x+r)%m for x in range(m))==list(range(m))
        assert all(((x+(x+r)%m)^r)&1==0 for x in range(m))
    groups = Counter()
    adds = Counter()
    exterior = 0
    for stage in stages:
        name, threads = stage["name"],stage["threads"]
        if name.startswith("io"):
            exterior += binary*2*4*threads
        elif name.startswith("ax"):
            adds["axes"] += 4*threads*(t if name.startswith("ax2") else t-1)
        elif name.startswith("star"):
            adds["stars"] += 4*threads*3
        elif name=="multiply8":
            i,j,h = stage["params"]
            assert threads==2*m*m*256 and h==i%(m//row["strips"])
            groups.update([(i,j),(i,j+1)])
            adds["first_projection"] += threads//256 * 2*m*(m-1)*k*k
        elif name.startswith("merge"):
            c = int(name[-1])
            a,b = stage["params"]
            free = min(gpu.ce.OMIT[c][2])
            assert free==0 or a!=2
            if free!=1 and b==2:  # skip the half with p1 excluded
                threads //= 2
            terms = [1,2,m,m][free]
            adds["second_projection"] += 4*threads*terms
        else:
            assert name=="zero_grid"
    assert groups == Counter(product(range(m),repeat=2))
    adds["point_inputs"] = 2*live*k*k
    assert adds==row["grid_adds"] and exterior==row["exterior"]
    assert row["inner"]==binary*12*64*live
    assert row["total"]==sum(adds.values())+row["inner"]+exterior+960*row["tiles"]

def verify(data):
    n = data["n"]
    plan, shaders, stats = gpu.specification(n,data["seed"],data["cycles"])
    assert data["sources"]==gpu.source_hashes()
    assert data["shaders"]=={p:digest(x) for p,x in shaders.items()}
    assert data["plan_sha256"]==digest(json.dumps(plan,sort_keys=True))
    assert data["stats"]==stats
    assert data["buffer_bytes"]=={k:4*n*n if isinstance(v,str) else v
                                  for k,v in plan["buffers"].items()}
    assert data["order"]==plan["order"] and data["warmups"]==plan["warmups"]==1
    assert len(data["order"])==4 and data["summary"]==gpu.summary(data)
    assert data["labels"]==list(gpu.LABELS)
    assert not data["metal_fast_math"] and not data["mps_allow_reduced_precision"]
    assert data["limit"]==2e-4 and set(data["errors"])==set(gpu.LABELS)
    for row in data["errors"].values():
        assert row["entries"]==n*n and row["passed"]
        assert 0<=row["relative_frobenius"]<data["limit"] and isfinite(row["max_abs"])
    assert data["integer"]==(n<=512)
    if data["integer"]:
        assert all(r["max_abs"]==0 for r in data["errors"].values())
    rng = gpu.np.random.default_rng(data["seed"])
    for key in ("a","b"):
        h = sha256()
        for i in range(0,n,128):
            x = (rng.integers(-1,2,(128,n)).astype("f4") if data["integer"]
                 else rng.standard_normal((128,n),dtype="f4"))
            h.update(x)
        assert h.hexdigest()==data["inputs"][key]
    audit_cycle(plan["methods"]["cycle"],stats["cycle"])
    control = check_cycle_control.verify(n)
    assert all(control[key]==stats["standard"][key] for key in ("products","total"))
    assert control["leaves"]==stats["standard"]["tiles"]
    if n==8192:
        optimal = cycle_bound.box(n,n,n)[0]-n*n
        assert optimal==control["total"]==379244081472
        assert stats["cycle"]["ideal"]==276730476096


def summarize(rows):
    def times(clock,label):
        return [x for d in rows for x in d[clock][label]]
    stats = rows[0]["stats"]
    n = rows[0]["n"]
    assert all(d["n"]==n and stats==d["stats"] for d in rows)
    record = dict(n=n,pairs=4*len(rows))
    for name in ("standard","cycle"):
        record[name+"_ops"] = stats[name]["total"]
    record["ops_saved_pct"] = round(100*(1-record["cycle_ops"]/record["standard_ops"]),6)
    for clock,key in (("samples_ms","gpu"),("submit_ms","wall")):
        for label in gpu.LABELS:
            record[key+"_"+label+"_ms"] = round(median(times(clock,label)),6)
        for label in gpu.LABELS[1:]:
            ratios = [a/b for a,b in zip(times(clock,"cycle"),times(clock,label),strict=True)]
            record[key+"_vs_"+label] = round(median(ratios),8)
            record[key+"_wins_"+label] = sum(x<1 for x in ratios)
        record[key+"_paired_pct"] = round(100*median(
            1-a/b for a,b in zip(times(clock,"cycle"),times(clock,"standard"),strict=True)),6)
    for label in gpu.LABELS:
        record[label+"_max_rel"] = max(d["errors"][label]["relative_frobenius"] for d in rows)
    return record


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    rows = {}
    device = set()
    for path in sorted(ROOT.glob("*.json")):
        d = json.loads(path.read_bytes())
        n = d["n"]
        assert path.stem==f'{n}-{d["seed"]}'
        verify(d)
        device.add((d["device"],d["os"],d["numpy"]))
        rows.setdefault(n,[]).append(d)
    assert set(rows)=={128,256,512,2048,4096,8192} and len(device)==1
    results = []
    for n in sorted(rows):
        offsets = [138927] if n<=512 else [138927,381719,573047]
        assert sorted(r["seed"]-n for r in rows[n])==offsets
        assert len({r["inputs"]["a"] for r in rows[n]})==len(offsets)
        if n>512:
            results.append(summarize(rows[n]))
    writer = csv.DictWriter(sys.stdout,results[0].keys(),lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)


if __name__=="__main__":
    main()
