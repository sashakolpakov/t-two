"""Single-queue FP32 trials at 9216 and 10240 with matched register and MPS controls."""
from argparse import ArgumentParser
import json
from pathlib import Path
import time
from unittest.mock import patch

import wide_metal as wm
import wide_control
import fragment_cut as fc

ct,pt = fc.ct,fc.pt
RS,RG = fc.RS,fc.RG
LIFT = ("wide","wide_reg")
CONTROLS = ("fixed3","s4",RS,RG,"deep","mps")
COHORTS = {"wide":(*CONTROLS,*LIFT), "lift":("fixed3","mps",*LIFT), "binary":CONTROLS}
CHOICES = {512:"binary",1152:"lift",1280:"lift",9216:"wide",10240:"wide"}


def pins():
    return fc.pins()|{f:ct.rd.sg.digest(ct.rd.HERE/f) for f in (
        "wide_metal.py","larger_groups.py","wide_control.py","wide_trials.py")}


def method(n,label):
    if label in LIFT:
        k = 64 if n<2000 else 512
        return wm.build(n//(2*k),k,label=="wide_reg")
    if label=="deep":
        return wide_control.method(n)
    if label=="s4":
        return pt.standard4(n)
    return pt.rt.method(n,label)


def specification(n,cohort,seed):
    assert CHOICES[n]==cohort
    labels = COHORTS[cohort]
    order = ct.rd.orders(labels,seed,1)
    plan = dict(buffers=dict(a="a",b="b",out=4*n*n),order=order,methods={},warmups=1)
    text,stats,pool = {},{},{}
    for label in labels:
        code,stages,space,stats[label] = method(n,label)
        if code:
            text[label+".metal"] = code
        for stage in stages:
            if "source" in stage:
                stage["source"] = label+".metal"
        plan["methods"][label] = ct.cg.reserve(pool,space,stages)
    plan["buffers"].update(pool)
    assert sum(pool.values())+12*n*n<=3000*2**20
    return plan,text,stats,{}


guard = ct.cg.check_memory


def ready(size):
    # Wait before launch if the existing memory guard cannot pass.
    for _ in range(60):
        try:
            return guard(size)
        except RuntimeError as exc:
            if not (exc.args[0][0]=="memory guard" and size<=3000*2**20):
                raise
            time.sleep(3)
    return guard(size)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--size",type=int,required=True,choices=CHOICES)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--directory",type=Path,required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    n,seed = args.size,args.seed
    cohort = CHOICES[n]
    args.directory.mkdir(exist_ok=True,parents=True)
    path = args.directory/f"{cohort}-{n}-{seed}.json"
    tmp = path.with_suffix(".partial")
    if path.exists() or tmp.exists():
        parser.error("a record already exists")
    with (patch.object(ct.rd.tb,"pressure",pt.ready),patch.object(ct.cg,"check_memory",ready),
          patch.multiple(ct,specification=specification,hashes=pins,COHORTS=COHORTS)):
        d = ct.execute(n,cohort,seed,n<2000)
    with tmp.open("x") as stream:
        json.dump(d,stream,sort_keys=True,indent=2,allow_nan=False)
        stream.write("\n")
    path.hardlink_to(tmp)
    tmp.unlink()
    for label,e in d["errors"].items():
        assert e["passed"] and (n>=2000 or label in LIFT or not e["max_abs"])


if __name__=="__main__":
    main()
