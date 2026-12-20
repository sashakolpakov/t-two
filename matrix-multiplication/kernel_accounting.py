"""Match the complex 4096 arithmetic and check the saved Metal observations."""
import csv
from hashlib import sha256
from itertools import permutations, product
import json
import math
from pathlib import Path
from statistics import median

from interleaved import BASE, paired, plans
from check_polarization import fixture
from triangle_sections import schedule

ROOT = Path(__file__).resolve().parent


def arithmetic():
    n = 4096
    with (ROOT/"product-budget.tsv").open() as f:
        rec, = [x for x in csv.DictReader(f,delimiter="\t") if
                (x["order"],x["width"],x["menu"])==("4096","2","both")]
    L,R,l,r = (int(rec[k]) for k in ("L","R","new_L","new_R"))
    tag = "axes/32/32/1/0/0/4/paired/"
    assert rec["schedule"].startswith(tag)
    nd,ns = map(int,rec["schedule"][len(tag):].split("/"))
    a,ea,_ = BASE[32,1]
    b,eb,_ = BASE[32,0]
    plain,raw,changes = plans(32,32,1,0,0,4,2)[0]
    assert nd==ea*eb==changes[0][0] and ns<=changes[1][0]
    assert ns%3==nd%9==0
    assert (L,R)==(72811893696,52294932480)
    assert raw==a*b*192
    # Local means both input projections, dot products, signed output
    # merges, and both output differences. Everything else belongs outside.
    local0 = R+2401*(a-ea)*64
    local1 = raw+(a-ea)*(b-eb)*16
    print("outer change",plain-local1-(L-local0),"plain local change",local1-local0)
    print("bill if all paths plain",plain,raw)
    P,E = 16*15*14//3,16*15
    assert (P,E)==(1120,240)
    count = 2*(b-4*eb)
    section_l = 4*P*208+3*P*4*32+(3*P+2*E*13)*32
    section_r = 4*P*192
    covered_l,covered_r = count*section_l,count*section_r
    print("triangle sections, per section and total",count,section_l,section_r,covered_l,covered_r)
    # Stage reads 6 tiles for each of 3P differences, writes two. Every
    # product reads two and writes one. Gather reads 4P pure/mixed and 6P
    # edge contributions and writes P+2E. Fused input reads are 18P+2P.
    staged = (6*3+8+10)*P,(2*3+4)*P+P+2*E
    fused = (6*3+2+10)*P,4*P+P+2*E
    removed = sum(staged)-sum(fused)
    assert removed==12*P
    print("tile reads/writes",staged,fused,"logical bytes saved per batch of 32",removed*128*32)
    for k,num in ((1,ns),(2,nd)):
        for rot in product(range(3),repeat=k):
            assert fixture(4,rot,0,2)==paired(4,k,0,2)
        h,z = paired(4,k,0,2)
        plain += h*num
        raw -= z*num
        prod = 192*4**k
        linear = prod+16*3**k
        covered_l += num*(linear+h)
        covered_r += num*(prod-z)
        print("k, count, L increase, R saved",k,num,num*h,num*z)
    assert (plain,raw)==(l,r)
    print("combined circuit share, L, R and total",covered_l/l,covered_r/r,(covered_l+covered_r)/(l+r))
    return L,R,l,r


def observations():
    data = json.loads((ROOT/"joint-kernels.json").read_text())
    for name,h in data["sources"].items():
        assert sha256((ROOT/name).read_bytes()).hexdigest()==h, name
    assert [c["sections"] for c in data["triangles"]]==[16,32]
    assert [(c["k"],c["groups_per_rotation"]) for c in data["paths"]]==[(1,12288),(2,2048)]
    for c in data["integer"]+data["triangles"]+data["paths"]:
        labels = set(c["methods"])
        assert len(labels)==4 and labels==set(c["accuracy"])
        if not c["integer"]:
            assert c["warmups"]==6 and len(c["order"])==24
            assert set(map(tuple,c["order"]))==set(permutations(labels))
            assert all(a==b[::-1] for a,b in zip(c["order"][::2],c["order"][1::2],strict=True))
        assert not c["metal_fast_math"]
        errors = []
        for a in c["accuracy"].values():
            if "k" in c:
                assert len(a["errors"])==3**c["k"]
                assert a["entries"]==32*c["groups_per_rotation"]*9**c["k"]
                errors.extend(a["errors"].values())
            else:
                assert a["entries"]==c["sections"]*1600*32
                errors.append(a)
        if "sections" in c:
            assert len({a["sha256"] for a in c["accuracy"].values()})==1
        if c["integer"]:
            assert all(a["max_abs"]==0 for a in errors)
            continue
        peak = max(e["relative_frobenius"] for e in errors)
        assert peak<=data["threshold"]==2e-6
        print(c["device"],c.get("k","triangles"),"max error",peak,
              "buffers",sum(c["buffer_bytes"].values()))
        for clock in ("samples_ms","submit_ms"):
            raw = c[clock]
            assert set(raw)==labels
            assert all(len(seq)==24 and all(math.isfinite(x) and x>0 for x in seq) for seq in raw.values())
            times = {name:median(seq) for name,seq in raw.items()}
            assert times==c["median_"+clock]
            new,old = ("tile_mixed","tile_plain") if "k" in c else ("fused","staged")
            ratios = [a/b for a,b in zip(raw[new],raw[old],strict=True)]
            print(clock,times,"change %",100*(times[new]/times[old]-1),
                  "median paired change %",100*(median(ratios)-1),"wins",sum(x<1 for x in ratios))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    schedule()
    arithmetic()
    observations()
