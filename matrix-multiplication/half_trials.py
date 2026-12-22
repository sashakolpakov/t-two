"""Compare two unroll hints on both full direct C2 and two-strip Strassen."""
import json
from unittest.mock import patch
import direct_trials as dt
import strip_control as sc

ct,ROOT = dt.ct,dt.ROOT
LABELS = ("hs2","hs4","d2","d4")


def half(n):
    # The small case has five tile rows, so use its original legal width.
    if n==1280:
        return sc.method(n,"rs2")
    assert n==10240
    k,rows = n//8,n//16
    sc._check_layout(k,rows,False)
    src,original,space,stats = sc.quad_metal.method(n,"rs2")
    src = sc._maps(sc._leaf(src,k,rows),k,rows,49)
    steps = []
    for g in range(7):
        pack,leaf,scatter = original[3*g:3*g+3]
        steps.append(dict(pack,name=f"pack_y_{g}",buffers=["b","y"]))
        for offset in (0,rows*n//2):
            steps.extend((dict(pack,name=f"pack_x_{g}",buffers=["a","x"],
                               params=[offset],threads=rows*k//2),
                          dict(leaf,threads=49*rows*k//32),
                          dict(scatter,params=[offset],threads=rows*k//2)))
    return src,steps,dict(space,x=4*49*k*rows,z=4*49*k*rows),stats


def pins():
    return dt.pins() | {"half_trials.py":ct.rd.sg.digest(ROOT/"half_trials.py")}


def specification(n,cohort,seed):
    plan = dict(buffers=dict(a="a",b="b",out=4*n*n),order=ct.rd.orders(LABELS,seed,2),
                methods={},warmups=1)
    pool,text,stats = {},{},{}
    for label in LABELS:
        src,steps,space,stats[label] = half(n) if label.startswith("h") else dt.direct_cyclic.method(n)
        assert src.count("#pragma unroll 2\n")==1
        text[label+".metal"] = src.replace("#pragma unroll 2\n",f"#pragma unroll {label[-1]}\n")
        for step in steps:
            step["source"] = label+".metal"
        plan["methods"][label] = ct.cg.reserve(pool,space,steps)
    plan["buffers"].update(pool)
    assert sum(pool.values())+12*n*n<=2**31
    return plan,text,stats,{}


def verify(data):
    n,seed = data["n"],data["seed"]
    old = json.loads((ROOT/"strip-trials"/f"strip-{n}-{seed}.json").read_text())
    assert old["inputs"]==data["inputs"] and pins()==data["sources"]
    for label in LABELS:
        e = data["errors"][label]
        assert e["passed"] and e["entries"]==n*n
        prior = "c2" if label.startswith("d") else "rs2"
        assert e["sha256"]==data["warmup_hashes"][label]==old["warmup_hashes"][prior]
        assert len(data["samples_ms"][label])==8


def run(n,seed):
    dest = ROOT/"half-trials"/f"half-{n}-{seed}.json"
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        verify(json.loads(dest.read_text()))
        return
    engine = dt.st.dt
    with (patch.multiple(engine.bt.compact,specification=specification,pins=pins),
          patch.object(ct,"COHORTS",{"half":LABELS}),
          patch.multiple(ct.cn,compile_driver=engine.dv.compile_driver,driver_source=engine.dv.driver_source),
          patch.object(ct.rd,"verify",engine.verify if n==10240 else ct.rd.verify),
          patch.object(ct.rd.tb,"pressure",engine.bt.fc.pt.ready)):
        data = engine.bt.compact.observed(n,"half",seed,n==1280)
    verify(data)
    with dest.open("x") as f:
        json.dump(data,f,allow_nan=False,sort_keys=True,indent=2)
        f.write("\n")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable checks")
    for n,offsets in dt.st.ORDERS.items():
        for offset in offsets:
            run(n,n+offset)
