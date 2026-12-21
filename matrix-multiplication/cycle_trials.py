"""Native matrix multiplication trials. One queue and precision per cohort."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

import numpy as np

import cycle_native as cn
import cycle_patch
import cycle_control as cc
import cycle_gpu as cg
import cycle_metal as cm
import face_metal
import rank_duel as rd

COHORTS = dict(
    large=("fixed2","fixed3","s4","pair4","pair8","mps"),
    small=("cycle","standard","cycle_hw","standard_hw"),
    profile=("cycle","cycle_hw","patch_hw","standard","standard_hw"),
)
SOURCES = cg.SOURCES+("cycle_patch.py","cycle_native.py","face_metal.py","cycle_trials.py")


def hashes():
    return {k:rd.sg.digest(rd.HERE/k) for k in SOURCES}


def geometry(n):
    bit = (n.bit_length()-1)%2
    t = math.isqrt(n//(16*(1+bit)))
    assert 16*t*t*(1+bit)==n
    return t,bit


def pair_counts(n,depth):
    t,k = 2**depth,n>>(depth+1)
    per_pair = t**3+3*t*t
    dots = 3*per_pair + 7**depth
    # Four margins, the streamed inner sums, the row/column reductions
    # and the face joins. All exterior forms have exactly one evaluation.
    pair_maps = 4*t**3+10*t**2-6*t
    linear = (18*t*t+3*pair_maps+6*(7**depth-4**depth))*k*k
    return dict(leaf=k,tiles=dots,per_pair=per_pair,products=dots*k**3,
                linear=linear,total=linear+dots*(2*k-1)*k*k)


def method(n,label):
    if label in ("fixed2","fixed3"):
        depth = int(label[-1])
        k,count = n>>depth,7**(depth-1)
        plan,shaders,_ = rd.specification(n,["fixed2","fixed3"],1,1,None)
        space = {key:4*count*k*k for key in "xyz"}
        return (shaders[label+".metal"],plan["methods"][label],space,
                cg.strassen(n,depth))
    if label=="mps":
        return "",[dict(gemm=[n,n,n,1],buffers=["a","b","out"])],{},cg.strassen(n,0)
    if label in ("s4","pair4","pair8"):
        depth = 2 if label=="pair4" else 3
        code,stages,space = face_metal.build(n,label!="s4",depth)
        return code,stages,space,(cg.strassen(n,4) if label=="s4" else pair_counts(n,depth))
    hw = label.endswith("_hw")
    if label.startswith("standard"):
        code,stages,space = cc.build(n)
        for s in stages[:-1]:
            if s["name"]=="std_add" and s["buffers"][-1]=="out":
                s["split_after"] = True
        source = cn.native_standard(code) if hw else cm.HEADER+code
        return source,stages,space,cg.strassen(n,n.bit_length()-4)
    t,b = geometry(n)
    code,stages,space = (cycle_patch if label=="patch_hw" else cm).build(t,b)
    if hw:
        code = cn.native_cycle(code)
    return code,stages,space,cg.counts(t,b)


def specification(n, cohort, seed):
    labels = COHORTS[cohort]
    order = rd.orders(labels,seed,1) if cohort!="profile" else [list(labels)]
    methods,text,pool,stats,blocks = {},{},{},{},{}
    for name in labels:
        code,stages,space,stats[name] = method(n,name)
        path = name+".metal"
        if code:
            text[path] = code
        for s in stages:
            if "source" in s:
                s["source"] = path
        if cohort=="profile":
            blocks[name] = cn.instrument(stages)
        methods[name] = cg.reserve(pool,space,stages)
        stats[name]["stages"] = len(stages)
    return (dict(buffers=dict(a="a",b="b",out=4*n*n,**pool),
                 order=order,warmups=1,methods=methods),text,stats,blocks)


def panels(n,seed,integer):
    rng = np.random.default_rng(seed)
    for key in ("a","b"):
        for _ in range(n//128):
            yield key,(rng.integers(-1,2,(128,n)).astype("f4") if integer else
                       rng.standard_normal((128,n),dtype="f4"))


def profile_times(blocks, stdout):
    # Only diagnostics use extra boundaries. Discard the first (warmup)
    # interval vector. Gaps between command buffers remain in the full time.
    stamps = defaultdict(list)
    for line in stdout.splitlines():
        name,ms = line.split()
        stamps[name].append(float(ms))
    assert stamps.keys()==blocks.keys()
    result = {}
    for name,parts in blocks.items():
        assert len(stamps[name])==2*len(parts)
        sums = Counter()
        for key,v in zip(parts,stamps[name][len(parts):],strict=True):
            assert math.isfinite(v) and v>=0
            sums[key] += v
        result[name] = dict(times_ms=stamps[name],group_ms=dict(sums))
    return result

def execute(n,cohort,seed,integer):
    pins = hashes()
    plan,text,stats,blocks = specification(n,cohort,seed)
    size = 8*n*n+sum(x for x in plan["buffers"].values() if isinstance(x,int))
    labels = COHORTS[cohort]
    print(cohort,n,seed,"shared MiB",size/2**20,flush=True)
    cg.check_memory(size)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        cn.compile_driver(root,cohort=="profile")
        mapping = cn.check_layout(root) if cohort!="large" else None
        with (root/"a").open("wb") as a, (root/"b").open("wb") as b:
            for key,panel in panels(n,seed,integer):
                panel.tofile(a if key=="a" else b)
        inputs = {k:rd.sg.digest(root/k) for k in "ab"}
        for path,src in text.items():
            (root/path).write_text(src)
        (root/"plan.json").write_text(json.dumps(plan,sort_keys=True))
        free = cg.check_memory(size)
        start = datetime.now(timezone.utc).isoformat()
        r = subprocess.run([str(root/"driver")],cwd=root,check=True,
                           stdout=subprocess.PIPE,text=True)
        end = datetime.now(timezone.utc).isoformat()
        data = json.loads((root/"results.json").read_bytes())
        assert sum(data["buffer_bytes"].values())==size
        assert data.pop("methods")==plan["methods"]
        assert data["order"]==plan["order"] and data["warmups"]==1
        assert not data["mps_allow_reduced_precision"] and not data["metal_fast_math"]
        print("GPU medians", {k:round(rd.median(v),2) for k,v in data["samples_ms"].items()},
              flush=True)
        rd.tb.pressure()
        errors = rd.verify(root,n,labels)
        print("Relative errors", {k:round(v["relative_frobenius"],9)
                                  for k,v in errors.items()},flush=True)
        assert pins==hashes()
        data.update(n=n,seed=seed,cohort=cohort,integer=integer,errors=errors,
                    inputs=inputs,limit=rd.sg.LIMIT,stats=stats,labels=labels,
                    profile=profile_times(blocks,r.stdout) if blocks else None,
                    sources=pins,plan_sha256=rd.sg.digest(root/"plan.json"),
                    shaders={p:rd.tb.digest(s) for p,s in text.items()},
                    driver_sha256=rd.sg.digest(root/"native.mm"),pair_positions=mapping,
                    build=rd.vg.BUILD[:-1]+["native.mm"],numpy=np.__version__,
                    start=start,end=end,free_pct_before=free)
    return data


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--size",type=int,required=True)
    ap.add_argument("--cohort",choices=COHORTS,required=True)
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--directory",type=Path,required=True)
    args = ap.parse_args()
    n,seed,cohort = args.size,args.seed,args.cohort
    integer = n==512
    if not __debug__ or n not in (512,2048,4096,8192) and (n!=6144 or cohort!="large"):
        ap.error("enable assertions and use a supported test size")
    args.directory.mkdir(exist_ok=True,parents=True)
    path = args.directory/f"{cohort}-{n}-{seed}.json"
    if path.exists():
        ap.error("record already exists")
    data = execute(n,cohort,seed,integer)
    tmp = path.with_suffix(".partial")
    with tmp.open("x") as f:
        json.dump(data,f,allow_nan=False,sort_keys=True,indent=2)
        f.write("\n")
    path.hardlink_to(tmp)
    tmp.unlink()
    if not all(x["passed"] and (not integer or x["max_abs"]==0)
               for x in data["errors"].values()):
        raise ArithmeticError("accuracy failure, record preserved")


if __name__=="__main__":
    main()
