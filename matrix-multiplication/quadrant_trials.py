"""Counterbalanced quadrant trials against the pinned strip controls."""
from pathlib import Path
import json
from unittest.mock import patch
import quadrant_cyclic
import strip_trials as st

ct = st.ct
LABELS = ("rs2","rg2","rsq","q2")
ROOT = Path(__file__).resolve().parent


def pins():
    return st.pins() | {f:ct.rd.sg.digest(ROOT/f) for f in ("quadrant_cyclic.py","quadrant_trials.py")}


def specification(n,cohort,seed):
    plan = dict(buffers=dict(a="a",b="b",out=4*n*n),order=ct.rd.orders(LABELS,seed,2),
                methods={},warmups=1)
    pool,text,stats = {},{},{}
    for label in LABELS:
        src,steps,space,stats[label] = (quadrant_cyclic.method(n) if label=="q2" else
                                        st.strip_control.method(n,label))
        text[label+".metal"] = src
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
        assert e["sha256"]==data["warmup_hashes"][label]==old["warmup_hashes"]["c2" if label=="q2" else label]
        assert len(data["samples_ms"][label])==8


def run(n,seed):
    dest = ROOT/"quadrant-trials"/f"quadrant-{n}-{seed}.json"
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        verify(json.loads(dest.read_text()))
        return
    dt = st.dt
    with (patch.multiple(dt.bt.compact,specification=specification,pins=pins),
          patch.object(ct,"COHORTS",{"quadrant":LABELS}),
          patch.multiple(ct.cn,compile_driver=dt.dv.compile_driver,driver_source=dt.dv.driver_source),
          patch.object(ct.rd,"verify",dt.verify if n==10240 else ct.rd.verify),
          patch.object(ct.rd.tb,"pressure",dt.bt.fc.pt.ready)):
        data = dt.bt.compact.observed(n,"quadrant",seed,n==1280)
    verify(data)
    with dest.open("x") as f:
        json.dump(data,f,allow_nan=False,sort_keys=True,indent=2)
        f.write("\n")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable checks")
    for n,offsets in st.ORDERS.items():
        for offset in offsets:
            run(n,n+offset)
