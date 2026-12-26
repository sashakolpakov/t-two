"""Compare the masked projection with two-strip Strassen in a common 1993.25 MiB Metal pool."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

from hexagon_masks import Q, MASKS, SEEDS, groups
from hexagon_masks_cuda import generate
import live_metal as live
import structured_metal as sm

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "hexagon-masks"
N = live.N
K = N // Q
STRIDE = 60 * 4 * K*K
METHODS = ("hs2", "structured")


def shader(gates, g):
    # The block addresses are global. Each group overwrites its two rows,
    # writing zeros explicitly at every destination with an empty form.
    maps = sm.transforms(gates,Q,K)
    assert all(not row or i//(2*Q)==g for i,row in enumerate(maps[2]))
    text = sm.shader(maps,Q,K)
    old = "uint row=gid/N"
    assert text.count(old)==1
    return text.replace(old,f"gid += {2*g*K*N}u;\n    {old}")


def specification(mask,seed):
    (plan,shaders,stats,blocks),audit = live.pinned_plan(seed)
    for label in ("d2","mps"):
        del plan["methods"][label],stats[label]
    del shaders["d2.metal"]
    plan["order"] = live.frozen.ct.rd.orders(METHODS,seed,4)
    # HS2's 49 full right operands need 306.25 MiB, its two half-height
    # batches need 153.125 MiB each. Keep the original aggregate budget,
    # moving the space previously used by D2 to the two smaller buffers.
    total = sum(plan["buffers"][f"tmp{i}"] for i in range(3))
    plan["buffers"].update(tmp0=total-2*STRIDE,tmp1=STRIDE,tmp2=STRIDE)
    assert total+12*N*N == sum(audit["buffer_bytes"].values()) < 2**31
    assert total-2*STRIDE >= max(4*49*(N//8)**2, STRIDE)
    assert STRIDE >= 4*49*(N//8)*(N//16)
    for label in METHODS[1:]:
        stages = []
        sizes = []
        for g,gates in enumerate(groups(mask,label=="structured")):
            count = len(gates)
            assert 0 < count <= 60
            sizes.append(count)
            source = f"{label}-{g}.metal"
            shaders[source] = shader(gates,g)
            stages.extend([
                dict(name="pack", source=source, threads=count*K*K,
                     buffers=["a","b","tmp0","tmp1"]),
                dict(gemm=[K,K,K,count], buffers=["tmp0","tmp1","tmp2"]),
                dict(name="unpack", source=source, threads=2*K*N,
                     buffers=["tmp2","out"])])
        assert len(sizes)==Q//2
        plan["methods"][label] = stages
        stats[label] = dict(leaf=K,batches=sizes,products=sum(sizes)*K**3)
    return plan,shaders,stats,blocks


def sources():
    files = ("hexagon_masks.py","hexagon_masks_metal.py","hexagon_masks_cuda.py",
             "structured_cubes.py","structured_metal.py","live_metal.py")
    return live.frozen.pins() | {"networks/"+f:sm.digest((HERE/f).read_bytes()) for f in files}


def run(mask,seed):
    spec = specification(mask,seed)
    def pinned(n,cohort,request):
        assert (n,cohort,request) == (N,mask,seed)
        return spec
    def panels(n,request,integer):
        assert n==N and request==seed and not integer
        for label,_,panel in generate(N,mask,seed):
            yield label,panel
    ct = live.frozen.ct
    engine = live.engine
    compact = engine.bt.compact
    with (patch.multiple(compact,specification=pinned,pins=sources),
          patch.multiple(ct,COHORTS={mask:METHODS},panels=panels),
          patch.multiple(ct.cn, compile_driver=engine.dv.compile_driver,
                         driver_source=engine.dv.driver_source),
          patch.object(ct.rd,"verify",engine.verify),
          patch.object(ct.rd.tb,"pressure",engine.bt.fc.pt.ready)):
        record = compact.observed(N,mask,seed,False)
    assert record["driver_sha256"] == sm.digest(live.engine.dv.driver_source().encode())
    assert all(err["passed"] and err["sha256"] == record["warmup_hashes"][method]
               for method,err in record["errors"].items())
    return record


def check(record,mask,seed):
    plan,shaders,stats,_ = specification(mask,seed)
    assert record["device"]=="Apple M5" and record["n"]==N
    assert (record["cohort"],record["seed"])==(mask,seed)
    assert record["plan_sha256"]==live.plan_digest(plan)
    assert record["driver_sha256"]==sm.digest(live.engine.dv.driver_source().encode())
    assert record["shaders"]=={n:sm.digest(t.encode()) for n,t in shaders.items()}
    assert record["sources"]==sources() and record["stats"]==stats
    assert record["warmup_order"]==sorted(METHODS) and record["warmups"]==1
    assert record["buffer_bytes"]==dict(plan["buffers"],a=4*N*N,b=4*N*N)
    assert not record["metal_fast_math"] and not record["mps_allow_reduced_precision"]
    assert record["limit"]==2e-4 and record["measured_start_unix"] < record["measured_end_unix"]
    hashes = {label:sha256() for label in "ab"}
    for label,_,panel in generate(N,mask,seed):
        hashes[label].update(panel)
    assert record["inputs"]=={label:h.hexdigest() for label,h in hashes.items()}
    for method in METHODS:
        e = record["errors"][method]
        assert e["passed"] and e["entries"]==N*N
        assert e["sha256"]==record["warmup_hashes"][method]
        assert 0 <= e["relative_frobenius"] < record["limit"]
    return sm.paired_stats(record,METHODS,("structured",),plan["order"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run",type=Path,help="new or partially populated output directory")
    mode.add_argument("--check",nargs="?",type=Path,const=OUTPUT,help="audit records without Metal")
    parser.add_argument("--masks",nargs="+",choices=MASKS,default=MASKS)
    parser.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS)
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    directory = args.run or args.check
    if args.run:
        directory.mkdir(exist_ok=True)
    for seed,mask in product(args.seeds,args.masks):
        path = directory/f"m5-{N}-{mask}-{seed}.json"
        if args.run and not path.exists():
            record = run(mask,seed)
            with path.open("x") as f:
                json.dump(record,f,indent=2,sort_keys=True,allow_nan=False)
                f.write("\n")
        else:
            record = json.loads(path.read_bytes())
        result = check(record,mask,seed)
        print(seed,mask,{k:round(median(v),3) for k,v in record["samples_ms"].items()},
              result["samples_ms"]["structured"],flush=True)


if __name__=="__main__":
    main()
