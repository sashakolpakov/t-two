"""Run complete two-method FP32 Metal trials with reusable active blocks on the M5."""
import argparse
from datetime import datetime, timezone
import json
from math import isfinite, sqrt
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
import plans as p


def inputs(root,q,w,seed):
    rng=np.random.default_rng(seed)
    counts=[len(blocks) for blocks in p.geometry(q,seed)[:2]]
    hashes={}
    for name,count in zip("ab",counts,strict=True):
        arr=rng.standard_normal((count,w,w),dtype="f4")
        hashes[name]=p.digest(arr)
        arr.tofile(root/name)
        del arr
    return hashes


def verify(root,q,w,seed,hashes):
    """Evaluate each requested output over all its paths, with double precision products and sums."""
    left,right,dest,groups=p.geometry(q,seed)
    def data(name,edges):
        path=root/name
        assert path.stat().st_size==4*len(edges)*w*w
        return np.memmap(path,dtype="f4",mode="r",shape=(len(edges),w,w))
    a,b=data("a",left),data("b",right)
    outputs={m:data(m+".bin",dest) for m in hashes}
    paths=[[] for _ in dest]
    for l,r,o in sum(groups,[]):
        paths[o].append((l,r))
    total=0.0
    sums=dict.fromkeys(hashes,0.0)
    peak=dict.fromkeys(hashes,0.0)
    for o,terms in enumerate(paths):
        # Only one output block at a time. Panel large dense rows.
        pairs=[(a[l],b[r].astype("f8")) for l,r in terms]
        for start in range(0,w,1024):
            rows=slice(start,start+1024)
            ref=None
            for l,r in pairs:
                term=l[rows].astype("f8")@r
                if ref is None:
                    ref=term
                else:
                    ref+=term
            total+=float(np.sum(ref*ref))
            for m,c in outputs.items():
                diff=c[o,rows]-ref
                err=float(np.max(np.abs(diff)))
                assert isfinite(err)
                peak[m]=max(peak[m],err)
                sums[m]+=float(np.sum(diff*diff))
    assert 0<total<float("inf")
    result={}
    for m,arr in outputs.items():
        sha=p.digest(arr)
        assert sha==hashes[m]
        rel=sqrt(sums[m]/total)
        if not rel<p.LIMIT:
            raise ArithmeticError(f"{m} failed tolerance at {rel}")
        result[m]=dict(relative_frobenius=rel,max_absolute=peak[m],sha256=sha)
    return result


def guard(root,bytes_needed):
    assert 0<bytes_needed<=2112*p.MIB
    if shutil.disk_usage(root).free<3*bytes_needed:
        raise RuntimeError("Insufficient temporary disk space")
    status=subprocess.check_output(["memory_pressure"],text=True)
    free=re.search(r"System-wide memory free percentage: (\d+)%",status)
    if not free or int(free[1])<25:
        raise RuntimeError("Free memory before running")
    return int(free[1])


def case(root,q,w,seed,pair,hashes):
    schedule,metal,sizes=p.plan(q,w,seed,pair)
    raw_plan=p.payload(schedule)
    (root/"plan.json").write_bytes(raw_plan)
    (root/"signed.metal").write_text(metal)
    free=guard(root,sum(sizes.values()))
    subprocess.run([root/"driver"],cwd=root,check=True)
    raw=json.loads((root/"results.json").read_bytes())
    assert raw["buffer_bytes"]==sizes and raw.pop("methods")==schedule["methods"]
    assert raw["order"]==schedule["order"] and raw["warmups"]==2
    assert not raw["metal_fast_math"] and not raw["mps_allow_reduced_precision"]
    assert raw["device"]=="Apple M5"
    errors=verify(root,q,w,seed,raw["warmup_hashes"])
    for m in pair:
        (root/(m+".bin")).unlink()
    row=dict(q=q,width=w,n=q*w,seed=seed,control=pair[0],candidate=pair[1],inputs=hashes,
             counts={m:p.counts(q,w)[m] for m in pair},entries=len(p.geometry(q,seed)[2])*w*w,
             errors=errors,plan_sha256=p.digest(raw_plan),metal_sha256=p.digest(metal.encode()),
             free_pct_before=free,order=raw.pop("order"),gpu_ms=raw.pop("samples_ms"),
             wall_ms=raw.pop("submit_ms"),native=raw)
    from statistics import median
    a,b=[row["gpu_ms"][m] for m in pair]
    print(q,w,seed,*pair,round(median(a),4),round(median(b),4),
          round(100*median(1-y/x for x,y in zip(a,b,strict=True)),3),flush=True)
    return row


def suite(output,dense,cycle):
    from audit import pins
    report=dict(source_sha256=pins(),device="Apple M5",build=p.BUILD,numpy=np.__version__,
                tolerance=p.LIMIT,start=datetime.now(timezone.utc).isoformat(),dense=dense,
                cycle=cycle,cases=[])
    with TemporaryDirectory(dir=p.HERE) as folder:
        root=Path(folder)
        (root/"native.mm").write_text(p.driver_source())
        subprocess.run(p.BUILD,cwd=root,check=True)
        for q,widths in ((16,cycle),(1,dense)):
            for w in widths:
                for seed in p.SEEDS:
                    hashes=inputs(root,q,w,seed)
                    pairs=p.PAIRS if q==16 else p.PAIRS[:1]
                    for pair in pairs if seed==p.SEEDS[0] else pairs[::-1]:
                        report["cases"].append(case(root,q,w,seed,pair,hashes))
    report["end"]=datetime.now(timezone.utc).isoformat()
    with output.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--dense",nargs="*",type=int,choices=p.DENSE,default=list(p.DENSE))
    parser.add_argument("--cycle",nargs="*",type=int,choices=p.CYCLE,default=list(p.CYCLE))
    args=parser.parse_args()
    if not __debug__ or args.output.exists() or not (args.dense or args.cycle):
        parser.error("Enable assertions, choose sizes and supply a new output name")
    suite(args.output,args.dense,args.cycle)
