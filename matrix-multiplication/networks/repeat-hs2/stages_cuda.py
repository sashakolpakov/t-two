"""Profile the same Gaussian dense pairs by stage, outside the primary timing experiment."""
import argparse
from contextlib import chdir
from hashlib import sha256
import inspect
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
LABELS = ("hs2", "d2")
SEEDS = (20261222, 20261223)
ORDERS = (10240, 20480)
STAGES = ("prepare", "multiply", "recover")
GROUP = dict(front="prepare", map="prepare", pack="prepare", leaf="multiply",
             adj="recover", finish="recover", scatter="recover")


def digest(file):
    return sha256(Path(file).read_bytes()).hexdigest()


def groups(plan):
    return {m: [GROUP[s["name"].split("_")[0].rstrip("0123456789")] for s in plan["methods"][m]]
            for m in LABELS}


def run(folder, output):
    sys.path.insert(0, str(folder))
    import timing
    from timing import cp
    import cuda_trials
    from masked_pairs_cuda import orders

    n = int(folder.name)
    plan = json.loads(Path("plan.json").read_text())
    assert plan["buffers"]["out"] == n*n*4
    meta = timing.guard({10240: 9, 20480: 24}[n])
    meta.update(n=n, groups=groups(plan), cases=[], profiler=digest(__file__),
                sources={f: digest(f) for f in ("plan.json","cuda_trials.py","d2.cu","hs2.cu")})
    pool = {name: cp.empty(size//4, dtype="f4") for name,size in plan["buffers"].items()}
    a,b,out = [pool[k].reshape(n,n) for k in ("a","b","out")]
    methods = {m: cuda_trials.build(m,plan["methods"][m],pool) for m in LABELS}
    tasks = {m: inspect.getclosurevars(f).nonlocals["tasks"] for m,f in methods.items()}
    events = {m: [cp.cuda.Event() for _ in range(1+len(tasks[m]))] for m in LABELS}
    for markers in events.values():
        for event in markers:
            event.record()
    cp.cuda.Stream.null.synchronize()

    def profile(name):
        markers = events[name]
        markers[0].record()
        for mark,(fn,args,kw) in zip(markers[1:],tasks[name],strict=True):
            fn(*args,**kw)
            mark.record()
        markers[-1].synchronize()
        return [cp.cuda.get_elapsed_time(x,y) for x,y in zip(markers,markers[1:])]

    for seed in SEEDS:
        hashes = timing.generate(a,b,seed,"normal")
        ref = timing.reference(a,b)
        norm = float(cp.linalg.norm(ref))

        def validate(m):
            out.fill(cp.nan)
            profile(m)
            e = timing.check(out,ref,norm)
            assert 0 <= e["relative"] < 2e-4
            return e

        errors = {m:validate(m) for m in LABELS}
        cp.cuda.Stream.null.synchronize()
        order = orders(LABELS,seed)
        samples = {m:[] for m in LABELS}
        for row in order:
            for name in row:
                samples[name].append(profile(name))
        replay = {m:validate(m) for m in LABELS}
        assert replay == errors
        meta["cases"].append(dict(seed=seed, order=order, hashes=hashes, norm=norm,
                                  errors=errors, replay=replay, launch_ms=samples))
        del ref
        print(n,seed,"profiled",flush=True)
    with output.open("x") as stream:
        json.dump(meta,stream,allow_nan=False)
        stream.write("\n")


def audit(n, plan, directory):
    record = json.loads((directory/f"stages-{n}.json").read_text())
    main = json.loads((directory/"cuda-dense"/f"d2-pairs-{n}-a6000.json").read_text())
    for k in ("n","device","gpu","driver","runtime","cupy","numpy","cublas","tf32","sources","limit_gib"):
        assert main[k]==record[k],k
    assert record["profiler"]==digest(__file__) and record["groups"]==groups(plan)
    by_method = {m:[] for m in LABELS}
    for case,ref in zip(record["cases"],main["cases"],strict=True):
        for field in ("seed","order","hashes","norm","errors","replay"):
            assert case[field]==ref[field],field
        for m in LABELS:
            assert len(case["launch_ms"][m])==8
            for samples in case["launch_ms"][m]:
                assert all(isfinite(t) and t>=0 for t in samples)
                row = dict.fromkeys(STAGES,0.)
                for kind,t in zip(record["groups"][m],samples,strict=True):
                    row[kind] += t
                assert all(t>0 for t in row.values())
                row["maps"] = row["prepare"]+row["recover"]
                row["total"] = sum(samples)
                by_method[m].append(row)
    def medians(rows):
        return {k:round(median(v[k] for v in rows),6) for k in rows[0]}
    diffs = [{k:b[k]-a[k] for k in a} for a,b in zip(*by_method.values(),strict=True)]
    return {m:medians(v) for m,v in by_method.items()} | {"d2_minus_hs2":medians(diffs)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--plan",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    if args.check:
        import live_cuda
        files = live_cuda.export_checkout()
        live_cuda.verify_sources(files)
        for n in ORDERS:
            print(n,audit(n,json.loads(files[f"{n}/plan.json"]), HERE))
    else:
        if args.plan.name not in map(str,ORDERS) or not args.output or args.output.exists():
            parser.error("specify one frozen plan directory and a fresh output path")
        folder,output=args.plan.resolve(),args.output.resolve()
        with chdir(folder):
            run(folder,output)
