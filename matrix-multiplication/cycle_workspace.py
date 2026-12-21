"""Run matched side-eight trials with overlapping lifetimes accounted for.

The same arena serves each complete product on the serial queue. During
the cycle the final destination doubles as the first projected input star.
The last kernel writes the entire output, after every reader of that star.
"""
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import time

import cycle_trials as ct
from cycle_trials import cn, cg, rd, np


def source(diagnostic):
    src = cn.driver_source(diagnostic)
    marker = "for (Buffer arg in args) [encoder setBuffer:arg offset:0 atIndex:index++];"
    assert src.count(marker)==1
    return src.replace(marker, """for (Buffer arg in args) {
                NSUInteger offset=[stage[@"offsets"][index] unsignedIntegerValue];
                check(offset < arg.length, @"Invalid arena offset");
                [encoder setBuffer:arg offset:offset atIndex:index++];
            }""")


def make_plan(n,cohort,seed):
    assert cohort in ("small","profile")
    plan,text,stats,blocks = ct.specification(n,cohort,seed)
    peak = 0
    for name,stages in plan["methods"].items():
        _,raw,space,_ = ct.method(n,name)
        offsets = {}
        original = set("ab")|{"out"}
        # a0 has no readers after the last multiply, so it can be backed by
        # out if small enough. No role aliases a simultaneous input/output.
        reuse = space.get("a0",4*n*n+1)<=4*n*n
        if reuse:
            assert raw[-1]["name"]=="io2" and "out" in raw[-1]["buffers"]
            assert all("out" not in s["buffers"] for s in raw[:-1])
            assert "a0" not in raw[-1]["buffers"]
        end = 0
        for buf,length in space.items():
            if reuse and buf=="a0":
                continue
            offsets[buf] = end
            end += (length+255)//256*256
        peak = max(peak,end)
        for st,orig in zip(stages,raw,strict=True):
            assert st["name"]==orig["name"]
            args = orig["buffers"]
            st["buffers"] = [key if key in original else
                             "out" if key=="a0" and reuse else "scratch" for key in args]
            st["offsets"] = [offsets.get(key,0) for key in args]
            regions = list(zip(st["buffers"],st["offsets"],strict=True))
            assert len(regions)==len(set(regions))
    plan["buffers"] = dict(a="a",b="b",out=4*n*n,scratch=peak)
    return plan,text,stats,blocks


def pins():
    return dict(ct.hashes(),cycle_workspace=rd.sg.digest(Path(__file__)))


def wait_for_normal(size):
    for _ in range(30):
        try:
            return cg.check_memory(size)
        except RuntimeError:
            time.sleep(2)
    raise RuntimeError("memory guard")


def run(n,cohort,seed,directory):
    pin = pins()
    path = directory/f"{cohort}-{n}-{seed}.json"
    assert not path.exists()
    plan,text,stats,blocks = make_plan(n,cohort,seed)
    size = 12*n*n+plan["buffers"]["scratch"]
    print(cohort,n,seed,"MiB",size/2**20,flush=True)
    assert size<=2500*2**20
    wait_for_normal(size)
    diagnostic = cohort=="profile"
    integer = n==512
    with TemporaryDirectory() as d:
        root = Path(d)
        native = root/"native.mm"
        native.write_text(source(diagnostic))
        subprocess.run(rd.vg.BUILD[:-1]+[str(native),"-o",str(root/"driver")],check=True)
        mapping = cn.check_layout(root)
        with (root/"a").open("wb") as a, (root/"b").open("wb") as b:
            for key,panel in ct.panels(n,seed,integer):
                panel.tofile(a if key=="a" else b)
        inputs = {k:rd.sg.digest(root/k) for k in "ab"}
        for name,code in text.items():
            (root/name).write_text(code)
        (root/"plan.json").write_text(json.dumps(plan,sort_keys=True))
        free = wait_for_normal(size)
        start = datetime.now(timezone.utc).isoformat()
        process = subprocess.run([str(root/"driver")],cwd=root,check=True,
                                 text=True,stdout=subprocess.PIPE)
        end = datetime.now(timezone.utc).isoformat()
        data = json.loads((root/"results.json").read_bytes())
        assert data.pop("methods")==plan["methods"] and data["order"]==plan["order"]
        assert sum(data["buffer_bytes"].values())==size
        assert not data["metal_fast_math"] and not data["mps_allow_reduced_precision"]
        print("GPU", {k:round(rd.median(v),2) for k,v in data["samples_ms"].items()},flush=True)
        wait_for_normal(3*4*n*n)
        errors = rd.verify(root,n,ct.COHORTS[cohort])
        print("Relative errors",{k:round(v["relative_frobenius"],9) for k,v in errors.items()},flush=True)
        assert pins()==pin
        data.update(n=n,seed=seed,cohort=cohort,integer=integer,inputs=inputs,
                    errors=errors,limit=rd.sg.LIMIT,stats=stats,labels=ct.COHORTS[cohort],
                    profile=ct.profile_times(blocks,process.stdout) if diagnostic else None,
                    sources=pin,plan_sha256=rd.sg.digest(root/"plan.json"),
                    shaders={p:rd.tb.digest(s) for p,s in text.items()},
                    driver_sha256=rd.sg.digest(native),pair_positions=mapping,
                    build=rd.vg.BUILD[:-1]+["native.mm"],numpy=np.__version__,
                    start=start,end=end,free_pct_before=free)
    partial = path.with_suffix(".partial")
    with partial.open("x") as f:
        json.dump(data,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    path.hardlink_to(partial)
    partial.unlink()
    assert all(e["passed"] and (not integer or e["max_abs"]==0) for e in errors.values())


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--size",type=int,choices=(512,2048,4096,8192),required=True)
    ap.add_argument("--cohort",choices=("small","profile"),required=True)
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--directory",type=Path,required=True)
    args = ap.parse_args()
    if not __debug__:
        ap.error("enable assertions")
    args.directory.mkdir(exist_ok=True,parents=True)
    run(args.size,args.cohort,args.seed,args.directory)
