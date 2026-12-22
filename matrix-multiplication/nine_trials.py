"""Interleaved end-to-end comparisons for the 27-row nine-label product."""
from argparse import ArgumentParser
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import compact_trials as compact
import cycle_trials as ct
import deferred_validation as dv
import nine_metal as nm

HERE = Path(__file__).resolve().parent
ROOT = HERE/"nine-trials"
LABELS = ("nine","six","fixed3","mps")
SIZES = {192:(2,8),384:(2,16),1536:(4,8),3072:(4,16)}
SEEDS = (712309,812357,912413)
ORDERS = {n:SEEDS[:1] if n==192 else SEEDS for n in SIZES}


base_hashes = ct.hashes

def pins():
    return base_hashes() | {p:ct.rd.sg.digest(HERE/p) for p in (
        "nine_metal.py","nine_trials.py","beyond_six.py","weighted_sections.py",
        "centered.py","projected_grid.py","deferred_validation.py","compact_trials.py")}


def six(n,k):
    t = next(i for i in range(2,17,2) if 2*i*i*k>=n)
    side = 2*t*t*k
    binary = int(k==16)
    src,steps,space = nm.cm.build(t,binary)
    src = nm.cn.native_cycle(src)
    stats = nm.cg.counts(t,binary)
    if side!=n:
        src += f"""
kernel void pad(device const float4 *x,device float4 *y,uint id [[thread_position_in_grid]]) {{
    uint r=id/{side//4}u,c=id%{side//4}u;
    y[id]=(r<{n}u && c<{n//4}u)?x[r*{n//4}u+c]:float4(0);
}}
kernel void crop(device const float4 *x,device float4 *y,uint id [[thread_position_in_grid]]) {{
    y[id]=x[id/{n//4}u*{side//4}u+id%{n//4}u];
}}
"""
        for step in steps:
            step["buffers"] = [dict(a="pa",b="pb",out="pa").get(x,x) for x in step["buffers"]]
        assert steps[-1]["name"]=="io2"
        steps = [dict(name="pad",threads=side*side//4,buffers=[x,"p"+x],source="six.metal")
                 for x in "ab"]+steps+[dict(name="crop",threads=n*n//4,buffers=["pa","out"],source="six.metal")]
        space.update(pa=4*side*side,pb=4*side*side)
    stats.update(padded=side,stages=len(steps))
    return src,steps,space,stats


def specification(n,cohort,seed):
    assert cohort=="ninegrid"
    t,k = SIZES[n]
    assert n==3*t**3*k
    plan = dict(buffers=dict(a="a",b="b",out=4*n*n),order=ct.rd.orders(LABELS,seed,2),
                methods={},warmups=1)
    pool,text,stats = {},{},{}
    for label in LABELS:
        src,steps,space,stats[label] = (nm.build(t,k) if label=="nine" else
                                       six(n,k) if label=="six" else ct.method(n,label))
        if src:
            text[label+".metal"] = src
        for step in steps:
            if "source" in step:
                step["source"] = label+".metal"
        plan["methods"][label] = ct.cg.reserve(pool,space,steps)
    plan["buffers"].update(pool)
    assert sum(pool.values())+12*n*n<=2**31
    return plan,text,stats,{}


def panels(n,seed,integer):
    rng = np.random.default_rng(seed)
    for key in "ab":
        for first in range(0,n,128):
            shape = (min(128,n-first),n)
            yield key,(rng.integers(-1,2,shape).astype("f4") if integer
                       else rng.standard_normal(shape,dtype="f4"))


def validate(d,n,seed):
    assert (d["n"],d["seed"],d["cohort"])==(n,seed,"ninegrid")
    assert tuple(d["labels"])==LABELS and d["sources"]==pins()
    for label in LABELS:
        e = d["errors"][label]
        assert e["entries"]==n*n and e["sha256"]==d["warmup_hashes"][label]
        assert e["passed"] and (n!=192 or e["max_abs"]==0),(n,seed,label,e)


def run(n,seed,root):
    root.mkdir(exist_ok=True,parents=True)
    path = root/f"nine-{n}-{seed}.json"
    if path.exists():
        validate(json.loads(path.read_text()),n,seed)
        return
    with (patch.multiple(compact,specification=specification,pins=pins),
          patch.multiple(ct,COHORTS={"ninegrid":LABELS},panels=panels),
          patch.multiple(ct.cn,compile_driver=dv.compile_driver,driver_source=dv.driver_source),
          patch.object(ct.rd.tb,"pressure",compact.wt.pt.ready)):
        d = compact.observed(n,"ninegrid",seed,n==192)
    validate(d,n,seed)
    with path.open("x") as f:
        json.dump(d,f,allow_nan=False,sort_keys=True,indent=2)
        f.write("\n")


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--directory",type=Path,default=ROOT)
    ap.add_argument("--size",type=int,choices=SIZES)
    args = ap.parse_args()
    if not __debug__:
        ap.error("enable assertions")
    for n,seeds in ORDERS.items():
        if args.size in (None,n):
            for seed in seeds:
                run(n,seed,args.directory)
