"""Replay paired timings and check source commitments without launching a GPU."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import csv
import json
import math
import re
import sys

import affine_planes as ap
import check_register_trials as prev
import plane_incidence
import plane_trials as pt
import check_lift_identity
import seven_trials as st
import fragment_cut as fc

ROOT = Path(__file__).resolve().parent/"plane-trials"
OFFSETS = (117197,387421,940369)
CYCLIC = (272533,720497,819835)
FRAGMENTS = (154261,426091,934357)
LIFT = (*pt.LIFT,*st.VARIANTS,*fc.VARIANTS)
FP = [(x,y) for x in fc.VARIANTS for y in (pt.RS,"fixed3",pt.RG)]+[
    ("early","late"), ("both","early"), ("both","late"),
    (pt.RG,pt.RS), (pt.RG,"fixed3"), (pt.RS,"fixed3")]
PAIRS = [(x,y) for x in ("incident",*st.VARIANTS)
         for y in (pt.RS,"fixed3",pt.RG)] + [
             ("seven","incident"), ("ahead","seven"), ("irregular","ahead"),
             ("delayed","irregular"), ("irregular","incident"),
             (pt.RG,pt.RS), (pt.RS,"fixed3")]
MATCHES = dict(
    main=[(x,y) for x in ("incident","plane_reg")
          for y in (pt.RS,"fixed3","s4",pt.RG)]
         + [("plane_reg","incident"),(pt.RG,pt.RS),(pt.RS,"fixed3"),(pt.RS,"s4")],
    layout=[("incident","contiguous"),("framed","incident"),
            ("incident",pt.RS),("framed",pt.RS),("contiguous",pt.RS)])


def digest(text):
    return sha256(text.encode()).hexdigest()


def verify_order(before,after):
    """Check each expression and destination and the new topological order."""
    def sections(source):
        result = re.findall(r"kernel void (\w+)\(([^}]+)\}",source)
        assert len(result)==51
        return result
    def stores(lines):
        return [s for s in lines if s.strip().startswith("y[")]
    for (name,v),(other,w) in zip(sections(before),sections(after),strict=True):
        assert name==other
        lines = w.splitlines()
        assert sorted(lines)==sorted(v.splitlines()) and stores(lines)==stores(v.splitlines())
        live = set()
        for line in lines:
            if "=" not in line:
                continue
            lhs,rhs = line.strip().split("=")
            assert set(re.findall(r"\b[uw]\d+\b",rhs))<=live
            if lhs.startswith("float "):
                assert lhs[6:] not in live
                live.add(lhs[6:])


def fragment_layout(n,text):
    # Each map acts independently of the scalar position. Prove that
    # moving the address map across the cut uses the same permutation.
    k,t = n//16,n//128
    for inputs in (False,True):
        seen = bytearray(k*k)
        for i in range(k*k):
            lane = i//(4 if inputs else 2)%32
            loc = (lane&17)|((lane&6)<<1)|((lane&8)>>2)
            tile = i//128*2+i//2%2 if inputs else i//64
            row,c = divmod(tile,t)
            r,s = row*8+loc//4,c*8+2*(loc%4)+i%2
            q = r*k+s
            assert not seen[q] and q//k*n+q%k==r*n+s
            seen[q] = 1
        assert all(seen)
    def kernels(key):
        code = text[key+".metal"]
        head,body = code.split("kernel void front0")
        parts = dict(re.findall(r"kernel void (\w+)\(([^}]+)\}","kernel void front0"+body))
        assert len(parts)==51
        return head,parts
    leaf,late = kernels("late")
    base = f"uint j=(i/{k})*{n}+i%{k};"
    for label,(left,right) in fc.VARIANTS.items():
        h,other = kernels(label)
        assert h==leaf
        for name,l in late.items():
            o = other[name]
            if (left and name.startswith("map")) or (right and name.startswith("adj")):
                lines = l.splitlines()
                at = next(i for i,line in enumerate(lines) if "float u0=" in line)
                old = "\n".join(lines[2:at]).strip()
                assert old.endswith(f"*{k}+tile%{t}*8+2*(loc%4)+i%2;")
                assert l.replace(old,"").replace("[j+","[i+")==o
                boundary = "front"+name[3] if name.startswith("map") else "finish"
                lifted = old.replace(f")*{k}+",f")*{n}+")
                assert other[boundary]==late[boundary].replace(base,lifted)
            elif not (left and name.startswith("front") or right and name=="finish"):
                assert l==o


def verify_stat(label,stat,stages,code,n):
    k = n//16
    if label in (pt.RS,pt.RG):
        prev.audit_shader(code,n,stages,stat,label)
        return
    if label in ("fixed3","s4"):
        d = 3 if label=="fixed3" else 4
        assert stat==pt.ct.cg.strassen(n,d)
        gems = [s["gemm"] for s in stages if "gemm" in s]
        assert gems==[[n>>d]*3+[49]]*7**(d-2)
        if d==4:
            # S4 shares one allocation for its two contiguous inputs.
            # Restore their two names and verify the exact original source.
            pre,tag,post = code.partition("kernel void outer0")
            off = (n//2)**2
            assert pre.count(f"a[{off}u+j+")==192
            pre = pre.replace(f"a[{off}u+j+","b[j+").replace(
                "device const float *a,","device const float *a,device const float *b,")
            post = post.replace(f"l[{off}u+id]=","r[id]=").replace(
                "device float *l, ","device float *l, device float *r,")
            assert pre+tag+post==pt.rt.method(n,"s4")[0]
        return
    assert label in LIFT
    basis = label=="framed"
    width = dict(contiguous=1629,seven=1230,ahead=1230,
                 irregular=1206,delayed=1206).get(label,1230 if label in fc.VARIANTS else 1286)
    assert all(sum(w)==width for w in stat["widths"])
    assert stat["map_words"]==(3*(256+327+2234)+4*width-327+3072*basis)*k*k
    assert stat["linear"]==(16457+5472*basis)*k*k
    assert stat["forward"]==[5027,4726,4726]
    assert len(stages)==67+6*basis
    sizes = 14*[144]+[104,114]
    assert all(len(set(s["buffers"]))==len(s["buffers"]) for s in stages)
    # Product scratch holds no output until the previous reader has run.
    products = [s for s in stages if "gemm" in s or s.get("name")=="leaf"]
    assert len(products)==len(sizes)
    assert all(s["buffers"][-1]=="out" for s in products)
    for j,p in enumerate(products):
        at = 2+4*basis+4*j+2
        assert stages[at]==p
        assert stages[at+1]["name"]==f"adj{j}" and stages[at+1]["buffers"][0]=="out"
    assert stages[-1]["buffers"][-1]=="out"
    # Count the explicit data movements directly from the one-wire shader
    # lines. The basis kernels contain 16 times as many threads.
    moves = 0
    for key,body in re.findall(r"kernel void (\w+)\(([^}]+)\}",code):
        if key=="leaf":
            continue
        size = k*k*(16 if key.startswith("basis") else 1)
        moves += size*(body.count("=x[")+body.count("y[")+body.count("]+="))
    assert moves==stat["map_words"]
    if label=="plane_reg" or label in fc.VARIANTS:
        assert all(p["threads"]==b*32*(k//32)**2 for p,b in zip(products,sizes,strict=True))
        assert stat["inner_maps"]==2234*(k//2)**2*(10*(k//32)+8)
        assert stat["total"]==2*stat["products"]+stat["inner_maps"]+stat["linear"]
        assert stat["total"]==k*k*(2234*117*k//64+20925)
        leaf = code.split("kernel void front0")[0]
        assert leaf.count("=0.0f;")==28 and leaf.count("mac(p")==28
        assert leaf.count("float2 w")==52 and leaf.count("z[")==16
        assert stat["leaf"]*2==k and stat["tiles"]==7*2234
    else:
        assert [s["gemm"] for s in products]==[[k,k,k,b] for b in sizes]
        assert stat["total"]==stat["linear"]+2234*(2*k-1)*k*k
        assert stat["leaf"]==k and stat["tiles"]==2234
    assert stat["products"]==stat["tiles"]*stat["leaf"]**3


def verify(d,n,seed,cohort):
    module = {"cyclic":st,"fragments":fc}.get(cohort,pt)
    plan,text,stats,_ = module.specification(n,cohort,seed)
    labels = module.COHORTS[cohort]
    assert (d["n"],d["seed"],d["cohort"])==(n,seed,cohort)
    assert d["labels"]==list(labels) and d["stats"]==stats
    assert d["sources"]==module.pins()
    assert d["driver_sha256"]==digest(pt.ct.cn.driver_source(False))
    assert d["build"]==pt.ct.rd.vg.BUILD[:-1]+["native.mm"]
    assert d["plan_sha256"]==digest(json.dumps(plan,sort_keys=True))
    assert d["shaders"]=={k:digest(src) for k,src in text.items()}
    assert d["buffer_bytes"]=={k:4*n*n if isinstance(x,str) else x
                               for k,x in plan["buffers"].items()}
    assert sum(d["buffer_bytes"].values())==2037*(n//16)**2*4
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
    for label,e in d["errors"].items():
        assert e["entries"]==n*n and e["passed"] and 0<=e["relative_frobenius"]<d["limit"]
        assert math.isfinite(e["max_abs"]) and re.fullmatch("[0-9a-f]{64}",e["sha256"])
        if n==512 and label not in LIFT:
            assert e["max_abs"]==e["relative_frobenius"]==0
        verify_stat(label,stats[label],plan["methods"][label],text[label+".metal"],n)
    if cohort=="fragments":
        fragment_layout(n,text)
        for label in ("early","both"):
            assert stats[label]==stats["late"]
            assert d["errors"][label]==d["errors"]["late"]
    if cohort=="cyclic":
        for label,other in (("seven","ahead"),("irregular","delayed")):
            assert d["errors"][label]==d["errors"][other]
            assert stats[label]==stats[other]
            verify_order(text[label+".metal"],text[other+".metal"])
    inputs = {k:sha256() for k in "ab"}
    for key,panel in pt.ct.panels(n,seed,n==512):
        inputs[key].update(panel)
    assert d["inputs"]=={k:h.hexdigest() for k,h in inputs.items()}


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--seven",action="store_true",help="check the seven-shift cohort")
    select.add_argument("--fragments",action="store_true",help="check register permutations")
    args = parser.parse_args()
    root = args.directory or (ROOT.with_name("seven-trials") if args.seven else ROOT)
    pairs = {"cyclic":PAIRS} if args.seven else MATCHES
    offsets = CYCLIC if args.seven else OFFSETS
    sizes = (512,8192)
    if args.fragments:
        root = args.directory or ROOT.with_name("fragment-trials")
        pairs,offsets,sizes = {"fragments":FP},FRAGMENTS,(512,4096,6144,8192)
    prev.circuit()
    check_lift_identity.verify()
    pt.pm.lm.verify()
    with prev.redirect_stdout(prev.StringIO()):
        ap.check()
        plane_incidence.verify()
        st.ic.verify()
    records = {}
    for n in sizes:
        for off in offsets[:1] if n==512 else offsets:
            seed = n+off
            for cohort in pairs:
                d = json.loads((root/f"{cohort}-{n}-{seed}.json").read_bytes())
                verify(d,n,seed,cohort)
                records[n,off,cohort] = d
            if "main" in pairs:
                other = records[n,off,"main"]
                assert other["inputs"]==d["inputs"]
                for label in set(other["labels"])&set(d["labels"]):
                    assert other["errors"][label]==d["errors"][label]
    assert len(list(root.glob("*.json")))==len(records) and not list(root.glob("*.partial"))
    assert len({(d["device"],d["os"],d["numpy"]) for d in records.values()})==1
    rows = []
    for n in sizes[1:]:
        for cohort,matches in pairs.items():
            data = [records[n,off,cohort] for off in offsets]
            rows.extend(dict(cohort=cohort,**prev.prior.summarize(data,x,y)) for x,y in matches)
    out = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)


if __name__=="__main__":
    main()
