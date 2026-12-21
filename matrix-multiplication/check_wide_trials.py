"""Audit the two wider tensors, the deeper Strassen control and recorded trials."""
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

import check_plane_trials as cp
import check_wide_lift
import wide_trials as wt

ROOT = Path(__file__).resolve().parent/"wide-trials"
OFFSETS = (193813,483953,748651)
PAIRS = [(x,y) for x in wt.LIFT for y in wt.CONTROLS]
PAIRS += [("wide_reg","wide"),(wt.RG,wt.RS),(wt.RS,"fixed3"),
          ("deep",wt.RS),("deep","s4"),("deep","fixed3"),("s4",wt.RS)]


def check_deep(n,code,stages,s):
    m,k,h = n//2,n//16,n//32
    assert s["tiles"]==7**5 and s["leaf"]==h
    assert s["products"]==7**5*h**3 and s["init_add"]==7**5*h*h
    assert s["outer_maps"]==6*(7**4-4**4)*k*k
    assert s["inner_maps"]==7**4*h*h*(10*(k//32)+8)
    assert s["total"]==2*s["products"]+s["inner_maps"]+s["outer_maps"]
    head,tag,outer = code.partition("kernel void outer0")
    assert tag and outer==wt.pt.standard4(n)[0].partition(tag)[2]
    # Undo the concatenation of the two inputs. All inner commands must
    # then use exactly RS's code on the half-size operands.
    base = f"a[{m*m//2}u+j+"
    assert head.count(base)==head.count("a[j+")==192
    cluster = 4 if k%128==0 else 2 if k%64==0 else 1
    orig,steps,_,_ = wt.pt.rt.method(m,f"ss221{cluster}2")
    restore = head.replace(base,"b[j+").replace(
        "device const float2 *a,\n","device const float2 *a,device const float2 *b,\n")
    assert restore==orig+"\n"
    assert len(stages)==161
    for i in range(7):
        first,*body,last = stages[23*i:23*i+23]
        assert first["buffers"][:2]==["a","b"] and last["buffers"][1]=="out"
        assert first["name"]==f"outer{i}" and last["name"]==f"return{i}"
        raw = first["buffers"][-1]
        result = last["buffers"][0]
        x,y,z = body[1]["buffers"]
        assert len({x,y,z,raw,result})==5
        for j,(layer,child) in enumerate(zip(body,steps,strict=True)):
            assert layer["buffers"]==([raw,x,y],[x,y,z],[z,result])[j%3]
            assert (layer["name"],layer["threads"])==(child["name"],child["threads"])
    # One SIMD group per 32 x 32 tile. Only the scheduling cluster
    # differs from the earlier register checker at width 576.
    c = k//32
    assert {(g//cluster%c,g%cluster+g//(cluster*c)*cluster) for g in range(c*c)}=={
        (r,col) for r in range(c) for col in range(c)}


def tensor_proof(d):
    groups,layers,live,widths,forward = wt.wm.cut(d)
    assert live==4*d*d+8*d+7 and len(forward)==3
    assert sorted(sum(groups,[]))==list(range({9:3028,10:3990}[d]))
    assert len(widths)==len(groups)
    # Compare the actual cut against the uncut program on one vector
    # and one covector per slot. The trace proof itself is exhaustive.
    for s,t in enumerate(layers):
        x = [(j*j+17*j+13*s)%19-9 for j in range(4*d*d)]
        y = [(7*j+s)%23-11 for j in range(len(t.full.outputs))]
        p,acc = t.front.apply(x),[0]*live
        full = list(t.full.apply(x))
        for g,(args,suffix) in zip(groups,t.groups,strict=True):
            assert list(suffix.apply([p[i] for i in args]))==[full[i] for i in g]
            for j,v in zip(args,suffix.transpose([y[i] for i in g]),strict=True):
                acc[j] += v
        assert t.front.transpose(acc)==t.full.transpose(y)


def check_lift(n,label,code,plan,s):
    k = 64 if n<2000 else 512
    d = n//(2*k)
    reg = label=="wide_reg"
    rank = {9:3028,10:3990}[d]
    live = {9:403,10:487}[d]
    widths = {9:18*[80]+3*[60]+[67,55],
              10:10*[80]+10*[60]+5*[110]+2*[65]+[67,67]}[d]
    batches = {9:9*[128]+12*[136]+[130,114],
               10:10*[144]+15*[136]+2*[120]+[130,140]}[d]
    assert (s["order"],s["rank"],s["live"])==(2*d,rank,live)
    assert s["widths"]==widths and s["batches"]==batches
    assert len(plan)==3+4*len(batches)
    assert s["forward"]=={9:[6743,6370,6370],10:[8809,8356,8356]}[d]
    assert s["linear"]==(sum(s["forward"])+rank-4*d*d)*k*k
    assert s["map_words"]==(3*(4*d*d+live+rank)+4*sum(widths)-live)*k*k
    assert s["products"]==s["tiles"]*s["leaf"]**3
    if reg:
        assert s["leaf"]==k//2 and s["tiles"]==rank*7
        assert s["inner_maps"]==rank*(k//2)**2*(10*(k//32)+8)
        assert s["total"]==s["linear"]+2*s["products"]+s["inner_maps"]
        main = code.split("kernel void front0")[0]
        assert main.count("mac(p")==28 and main.count("=0.0f;")==28
        assert main.count("float2 w")==52 and main.count("z[")==16
    else:
        assert s["leaf"]==k and s["tiles"]==rank
        assert s["inner_maps"]==0
        assert s["total"]==s["linear"]+rank*(2*k-1)*k*k

    bodies = dict(re.findall(r"kernel void (\w+)\(([^}]+)\}",code))
    assert len(bodies)==3*(len(batches)+1)+int(reg)
    moves = ops = 0
    used = set()
    for name,body in bodies.items():
        if name=="leaf":
            continue
        # Single-assignment mapped wires. Count source accesses, non-copy
        # gates and accumulated stores separately, checking use order.
        defined = set()
        for line in body.splitlines():
            line = line.strip()
            if "=" not in line or line.startswith("uint "):
                continue
            lhs,rhs = line.split("=")
            assert set(re.findall(r"\b[uw]\d+\b",rhs))<=defined
            if lhs.startswith("float "):
                key = lhs[6:]
                assert key not in defined
                defined.add(key)
                ops += key.startswith("w")
        moves += body.count("=x[")+body.count("y[")+body.count("]+=")
        ops += body.count("]+=")
        if name.startswith("adj"):
            for pos,plus in re.findall(r"y\[[ij]\+(\d+)u\](\+?)=",body):
                z,r = divmod(int(pos),k*k)
                assert z<live and not r and bool(plus)==(z in used)
                used.add(z)
    assert used==set(range(live)) and moves*k*k==s["map_words"]
    assert ops*k*k==s["linear"]
    raw = [int(x) for x in re.findall(r"x\[j\+(\d+)u\]",bodies["front0"])]
    out = [int(x) for x in re.findall(r"y\[j\+(\d+)u\]",bodies["finish"])]
    assert sorted(raw)==[k*(r*n+c) for r in range(2*d) for c in range(2*d)]
    assert out==[k*(c*n+r) for r in range(2*d) for c in range(2*d)]
    assert plan[0]["buffers"][0]=="a" and plan[1]["buffers"][0]=="b"
    ca,cb = [stage["buffers"][1] for stage in plan[:2]]
    cc = plan[-1]["buffers"][0]
    assert plan[-1]["buffers"][1]=="out"
    for j,(count,width) in enumerate(zip(batches,widths,strict=True)):
        a,b,mid,adj = plan[2+4*j:6+4*j]
        x,y,z = mid["buffers"]
        assert len({ca,cb,cc,x,y})==5
        assert a["buffers"]==[ca,x] and b["buffers"]==[cb,y]
        assert z=="out" and adj["buffers"]==[z,cc]
        for stage,reads,writes in ((a,width,count),(b,width,count),(adj,count,width)):
            body = bodies[stage["name"]]
            assert body.count("=x[")==reads and body.count("y[")==writes
            assert stage["threads"]==k*k
        if reg:
            assert mid["name"]=="leaf" and mid["threads"]==count*32*(k//32)**2
        else:
            assert mid["gemm"]==[k,k,k,count]
    if reg:
        assert code.count(f"uint j=(tile/{k//8}*8+loc/4)*{n}+")==2
        assert code.count(f"uint j=(tile/{k//8}*8+loc/4)*{k}+")==len(batches)
        for p in (2,4):
            images = bytearray(k*k)
            for i in range(k*k):
                lane = i//p%32
                loc = (lane&17)|((lane&6)<<1)|((lane&8)>>2)
                tile = i//128*2+i//2%2 if p==4 else i//64
                r,c = divmod(tile,k//8)
                offset = (8*r+loc//4)*k+8*c+2*(loc%4)+i%2
                assert not images[offset]
                images[offset] = 1
            assert all(images)


def verify(d,n,seed):
    cohort = wt.CHOICES[n]
    plan,text,stats,_ = wt.specification(n,cohort,seed)
    labels = wt.COHORTS[cohort]
    assert (d["n"],d["cohort"],d["seed"])==(n,cohort,seed)
    assert d["labels"]==list(labels) and d["stats"]==stats
    assert d["sources"]==wt.pins()
    assert d["driver_sha256"]==cp.digest(wt.ct.cn.driver_source(False))
    assert d["plan_sha256"]==cp.digest(json.dumps(plan,sort_keys=True))
    assert d["shaders"]=={p:cp.digest(src) for p,src in text.items()}
    assert d["build"]==wt.ct.rd.vg.BUILD[:-1]+["native.mm"]
    assert d["buffer_bytes"]=={key:4*n*n if type(x)==str else x
                               for key,x in plan["buffers"].items()}
    total = sum(d["buffer_bytes"].values())
    assert total<=3000*2**20 and total<=d["recommended_max_working_set_bytes"]
    if cohort=="wide":
        assert total=={9216:2453,10240:2949}[n]*2**20 and d["free_pct_before"]>=44
    assert d["profile"] is None and d["integer"]==(n<2000)
    assert d["limit"]==0.0002 and d["threads_per_threadgroup"]==256
    assert not d["metal_fast_math"] and not d["mps_allow_reduced_precision"]
    assert d["pair_positions"]==[(i&17)|((i&6)<<1)|((i&8)>>2) for i in range(32)]
    assert d["order"]==plan["order"] and d["warmups"]==plan["warmups"]==1
    assert d["warmup_order"]==sorted(labels)
    for col in zip(*d["order"],strict=True):
        assert Counter(col)==Counter(labels)
    adj = Counter((i,j) for row in d["order"] for i,j in zip(row,row[1:]))
    assert all(adj[i,j]==int(i!=j) for i in labels for j in labels)
    for key in ("samples_ms","submit_ms"):
        assert set(d[key])==set(labels)
        for row in d[key].values():
            assert len(row)==len(labels) and all(math.isfinite(x) and x>0 for x in row)
    assert set(d["errors"])==set(labels)
    for label,r in d["errors"].items():
        assert r["passed"] and r["entries"]==n*n
        assert math.isfinite(r["max_abs"]) and 0<=r["relative_frobenius"]<d["limit"]
        assert re.fullmatch("[0-9a-f]{64}",r["sha256"])
        if n<2000 and label not in wt.LIFT:
            assert r["max_abs"]==r["relative_frobenius"]==0
        layers = plan["methods"][label]
        code = text.get(label+".metal")
        s = stats[label]
        if label=="mps":
            assert code is None and s==wt.ct.cg.strassen(n,0)
            assert layers==[dict(gemm=[n,n,n,1],buffers=["a","b","out"])]
        elif label=="deep":
            check_deep(n,code,layers,s)
        elif label in wt.LIFT:
            check_lift(n,label,code,layers,s)
        else:
            cp.verify_stat(label,s,layers,code,n)
    inputs = {k:sha256() for k in "ab"}
    for k,panel in wt.ct.panels(n,seed,n<2000):
        inputs[k].update(panel)
    assert d["inputs"]=={k:h.hexdigest() for k,h in inputs.items()}


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=ROOT)
    root = parser.parse_args().directory
    cp.prev.circuit()
    for d in (9,10):
        check_wide_lift.verify(2*d)
        with redirect_stdout(StringIO()):
            wt.wm.larger_groups.verify(d)
        tensor_proof(d)
    rows = []
    machines,paths = set(),set()
    for n,cohort in wt.CHOICES.items():
        data = []
        for offset in OFFSETS if n>=2000 else OFFSETS[:1]:
            seed = n+offset
            path = root/f"{cohort}-{n}-{seed}.json"
            paths.add(path)
            d = json.loads(path.read_bytes())
            verify(d,n,seed)
            machines.add((d["device"],d["os"],d["numpy"]))
            data.append(d)
        if n>=2000:
            rows.extend(cp.prev.prior.summarize(data,x,y) for x,y in PAIRS)
    assert len(machines)==1 and set(root.glob("*.json"))==paths
    assert not list(root.glob("*.partial"))
    out = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)


if __name__=="__main__":
    main()
