"""Recreate the register trial plans and compute paired summaries from the raw runs."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import redirect_stdout
import csv
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
import re
import sys

import register_trials as rt
import check_cycle_trials as prior
import check_pair_limit

ROOT = Path(__file__).resolve().parent/"register-trials"
OFFSETS = (184177,501103,764411)
G,S = "gs22142","ss22142"
MATCHES = ((G,"fixed3"),(G,S),(G,"s4"),(G,"fixed2"),(G,"mps"),(G,"g3"),
           ("g3","fixed3"),("g3",S),(S,"fixed3"),(S,"s4"),("s4","fixed3"),
           ("fixed2","fixed3"),("pair8","fixed3"),(G,"pair8"))


def circuit():
    with redirect_stdout(StringIO()):
        slots = rt.cp.circuits()
        rt.cp.verify(slots)
    for t,slot in zip(rt.tapes(),slots,strict=True):
        basis = [[2*int(i==j) for i in range(16)] for j in range(16)]
        assert list(zip(*map(t.apply,basis)))==slot
        for i,row in enumerate(slot):
            assert tuple(t.transpose([2*int(j==i) for j in range(48)]))==row


def audit_shader(code,n,steps,stat,label):
    # One 32-by-32 SIMD microtile. Review the generated arithmetic between
    # loop boundaries rather than treating the last split as shared.
    m = n//8
    count = 48 if label==G else 49
    pri = 3158 if label==G else 1674
    header,body = code.split("for (uint k=0; k<")
    assert body.startswith(f"{m//8}; k+=2) {{")
    loop,out = body.split("}",1)
    out = out.split("}",1)[0]
    assert header.count("=0.0f;")==28
    assert loop.count("mac(")==28 and loop.count("float2 w")==20
    assert out.count("float2 w")==32 and out.count("z[")==16
    assert len(steps)==21 and [s["name"] for s in steps[1::3]]==["leaf"]*7
    groups = sum(s["threads"] for s in steps[1::3])//32
    assert groups==7*count*(m//32)**2
    iters = groups*(m//16)
    assert stat["inner_maps"]==64*(20*iters+32*groups)
    assert stat["products"]==iters*28*8**3==stat["tiles"]*stat["leaf"]**3
    assert stat["init_add"]==groups*28*64
    assert stat["outer_maps"]==pri*m*m
    assert stat["total"]==2*stat["products"]+pri*m*m+stat["inner_maps"]
    h = m//2
    assert stat["total"]==h*h*((4914*h+15320) if label==G else (40131*h//8+9440))
    if label==G:
        gap = h*h*(819*h//8-5880)
        assert h>=58 and 0<48*gap<stat["total"] or h<58 and gap<=0
    # Group traversal, packed input pair addressing and output tiling.
    t = m//8
    width = min(4,t//4)
    blocks = {(g//width%(t//4),g%width+g//(width*t//4)*width)
              for g in range((t//4)**2)}
    assert blocks=={(i,j) for i in range(t//4) for j in range(t//4)}
    for r in range(t):
        for c in range(t):
            tile = r*t+c
            for lane in (0,31):
                idx = tile//2*64+lane*2+c%2
                assert 2*(tile//2*32+lane)+c%2==idx
                assert (idx//64*2+idx%2)*32+idx//2%32==tile*32+lane
    assert code.count("uint zidx=tile*64+lane*2;")==14
    assert len(re.findall(r"\bz\[\(zidx\+",code))==count*7



def verify(d,n,seed):
    labels = rt.COHORTS["main"]
    plan,text,stats,_ = rt.specification(n,"main",seed)
    assert (d["n"],d["seed"],d["cohort"])==(n,seed,"main")
    assert d["stats"]==stats and d["labels"]==list(labels)
    assert d["sources"]==rt.pins()
    digest = prior.digest
    assert d["driver_sha256"]==digest(rt.ct.cn.driver_source(False))
    assert d["build"]==rt.ct.rd.vg.BUILD[:-1]+["native.mm"]
    assert d["plan_sha256"]==digest(json.dumps(plan,sort_keys=True))
    assert d["shaders"]=={k:digest(src) for k,src in text.items()}
    assert d["buffer_bytes"]=={k:4*n*n if isinstance(x,str) else x
                               for k,x in plan["buffers"].items()}
    assert not d["metal_fast_math"] and not d["mps_allow_reduced_precision"]
    assert d["threads_per_threadgroup"]==256
    assert d["pair_positions"]==[(i&17)|((i&6)<<1)|((i&8)>>2) for i in range(32)]
    assert d["order"]==plan["order"] and d["warmups"]==plan["warmups"]==1
    assert d["profile"] is None and d["integer"]==(n==512) and d["limit"]==2e-4
    assert set(d["errors"])==set(labels)
    for key in ("samples_ms","submit_ms"):
        assert set(d[key])==set(labels)
        for v in d[key].values():
            assert len(v)==len(labels) and all(math.isfinite(x) and x>0 for x in v)
    for col in zip(*d["order"],strict=True):
        assert Counter(col)==Counter(labels)
    adjacent = Counter((i,j) for row in d["order"] for i,j in zip(row,row[1:]))
    assert all(adjacent[i,j]==int(i!=j) for i in labels for j in labels)
    for e in d["errors"].values():
        assert e["entries"]==n*n and e["passed"] and 0<=e["relative_frobenius"]<d["limit"]
        assert math.isfinite(e["max_abs"]) and re.fullmatch("[0-9a-f]{64}",e["sha256"])
        if n==512:
            assert e["max_abs"]==e["relative_frobenius"]==0
    inputs = {k:sha256() for k in "ab"}
    for key,panel in rt.ct.panels(n,seed,n==512):
        inputs[key].update(panel)
    assert d["inputs"]=={k:h.hexdigest() for k,h in inputs.items()}
    for label,stat in stats.items():
        stages = plan["methods"][label]
        if label in (G,S):
            audit_shader(text[label+".metal"],n,stages,stat,label)
            continue
        k = stat["leaf"]
        gems = [s["gemm"] for s in stages if "gemm" in s]
        assert all(x[:3]==[k]*3 for x in gems)
        count = sum(x[3] for x in gems)
        assert count==stat["tiles"] and stat["products"]==k**3*count
        if label=="pair8":
            assert [x[3] for x in gems]==[49]*7+([64]+[80]*8)*3
            ref = prior.check_pair_faces.shared_cost(8,k)
            assert count==ref["leaves"] and stat["total"]==ref["total"]
        elif label=="g3":
            assert 8*k==n and [x[3] for x in gems]==[48]*7
            assert stat["total"]==(672*k+2822)*k*k
        else:
            assert count==7**stat["depth"] and n==k<<stat["depth"]
            assert stat["total"]==count*(2*k-1)*k*k+6*(count*k*k-n*n)


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--directory",type=Path,default=ROOT)
    args = ap.parse_args()
    circuit()
    check_pair_limit.check_omissions()
    check_pair_limit.check_binary_slots()
    for t in range(2,7):
        check_pair_limit.check_lift(t)
    sizes = (512,4096,6144,8192)
    all_runs = []
    rows = []
    for n in sizes:
        runs = []
        for off in OFFSETS[:1] if n==512 else OFFSETS:
            seed = n+off
            d = json.loads((args.directory/f"main-{n}-{seed}.json").read_bytes())
            verify(d,n,seed)
            runs.append(d)
            all_runs.append(d)
        if n>512:
            rows.extend(prior.summarize(runs,a,b) for a,b in MATCHES)
    assert len(list(args.directory.glob("*.json")))==len(all_runs)
    assert not list(args.directory.glob("*.partial"))
    assert len({(d["device"],d["os"],d["numpy"]) for d in all_runs})==1
    csvout = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    csvout.writeheader()
    csvout.writerows(rows)


if __name__=="__main__":
    main()
