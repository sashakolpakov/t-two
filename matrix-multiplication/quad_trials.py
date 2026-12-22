"""Paired end-to-end Metal products with the original and tensor-square leaves."""
from argparse import ArgumentParser
import json
from pathlib import Path
from unittest.mock import patch

import deferred_trials as dt
import quad_metal as qm

ct = dt.ct
FILES = ("square_digit.py","two_pass_digit.py","quad_metal.py","quad_trials.py",
         "path_metal.py","path_coalescing.py","plane_incidence.py")
ORDERS = {1280:dt.bt.OFFSETS[:1],10240:dt.bt.OFFSETS}


def pins():
    return dt.pins() | {name:ct.rd.sg.digest(ct.rd.HERE/name) for name in FILES}


def specification(n,cohort,seed):
    assert cohort=="quad"
    order = ct.rd.orders(qm.LABELS,seed,1)
    plan = dict(buffers=dict(a="a",b="b",out=4*n*n),order=order,methods={},warmups=1)
    pool,text,stats = {},{},{}
    for label in qm.LABELS:
        code,stages,space,stats[label] = qm.method(n,label)
        text[label+".metal"] = code
        for stage in stages:
            stage["source"] = label+".metal"
        plan["methods"][label] = ct.cg.reserve(pool,space,stages)
    plan["buffers"].update(pool)
    assert sum(pool.values())+12*n*n==2602*4*(n//20)**2
    return plan,text,stats,{}


def run(n,seed):
    with (patch.multiple(dt.bt.compact,specification=specification,pins=pins),
          patch.object(ct,"COHORTS",{"quad":qm.LABELS}),
          patch.multiple(ct.cn,compile_driver=dt.dv.compile_driver,driver_source=dt.dv.driver_source),
          patch.object(ct.rd,"verify",dt.verify if n==10240 else ct.rd.verify),
          patch.object(ct.rd.tb,"pressure",dt.bt.fc.pt.ready)):
        return dt.bt.compact.observed(n,"quad",seed,n==1280)


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--size",type=int,choices=ORDERS,required=True)
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--directory",type=Path,required=True)
    args = ap.parse_args()
    n,seed = args.size,args.seed
    if not __debug__ or seed-n not in ORDERS[n]:
        ap.error("use the specified seeds and enable assertions")
    args.directory.mkdir(parents=True,exist_ok=True)
    dest = args.directory/f"quad-{n}-{seed}.json"
    tmp = dest.with_suffix(".partial")
    if dest.exists() or tmp.exists():
        ap.error("refusing to replace results")
    data = run(n,seed)
    with tmp.open("x") as stream:
        json.dump(data,stream,allow_nan=False,sort_keys=True,indent=2)
        stream.write("\n")
    dest.hardlink_to(tmp)
    tmp.unlink()
    for label,e in data["errors"].items():
        assert e["passed"] and e["sha256"]==data["warmup_hashes"][label]
        if n==1280 and label.startswith("r"):
            assert not e["max_abs"]
    assert data["measured_start_unix"] < data["measured_end_unix"]


if __name__=="__main__":
    main()
