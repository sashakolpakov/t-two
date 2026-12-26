"""Overlap the frozen 29-batch CUDA D2 schedule without changing any kernel."""
import argparse
from contextlib import chdir
from copy import deepcopy
from hashlib import sha256
import inspect
import json
from datetime import datetime, timezone
from pathlib import Path
import re
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import dense_pairs_cuda as pair

N = 10240
K = 512
SLOT = 144 * K*K
SEEDS = (20261222, 20261223)
LIMIT = 2e-4
PINNED = {
    "cuda_trials.py": "d6f664c54699950f4a9259ce44c06ff7a23a6b5d6aad40d08c992c5f28c26fc5",
    "plan.json": "c8e07cd41e60f9ab6a170a77d78777e3cf5073056cd4fb35050385e8509bc8aa",
    "d2.cu": "4dfc282beaf0b9ffedc95bec453ad65c8f1f5f361f9193c55fd7ebe918b1d28e",
    "hs2.cu": "b7cb74b082b365685244f27863532c928341e4951da8d9e9800997bbd1ca78ef",
}


def pins():
    return pair.sources() | {Path(__file__).name:sha256(Path(__file__).read_bytes()).hexdigest()}


def retarget(plan, code):
    """The low 144 output tiles are product scratch. The high tiles store read-only cuts."""
    steps = deepcopy(plan["methods"]["d2"])
    offsets = [int(x) for x in re.findall(r"cut\[i\+(\d+)u\]", code)]
    assert len(offsets) == code.count("cut[") and min(offsets) >= SLOT
    assert len(steps) == 119 and steps[-1]["name"] == "finish"
    for i in range(29):
        left,right,leaf,adj = steps[2+4*i:6+4*i]
        assert [s["name"] for s in (left,right,leaf,adj)] == [f"map0_{i}",f"map1_{i}","leaf",f"adj{i}"]
        batch,m,k = leaf["gemm"]
        assert m == k == K and batch*K*K <= SLOT
        assert leaf["buffers"] == ["tmp1","tmp2","out"] and adj["buffers"] == ["out","tmp0"]
        assert left["buffers"][-1] == "tmp1" and right["buffers"][-1] == "tmp2"
        if i % 2:
            left["buffers"][-1], right["buffers"][-1] = "x1", "y1"
            leaf["buffers"] = ["x1","y1","z1"]
            adj["buffers"][0] = "z1"
    return steps


def pipeline(steps, pool):
    import cuda_trials
    from timing import cp
    pool.update({k:cp.empty(SLOT, dtype="f4") for k in ("x1","y1","z1")})
    build = cuda_trials.build("d2", steps, pool)
    tasks = inspect.getclosurevars(build).nonlocals["tasks"]
    main = cp.cuda.Stream.null
    prepare, recover = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
    front = cp.cuda.Event(disable_timing=True)
    ready, product, released = [[cp.cuda.Event(disable_timing=True) for _ in range(29)]
                                for _ in range(3)]

    def dispatch(i):
        fn,args,kw = tasks[i]
        fn(*args, **kw)

    def run():
        dispatch(0)
        dispatch(1)
        front.record()
        prepare.wait_event(front)
        for i in range(29):
            start = 2+4*i
            with prepare:
                if i >= 2:
                    prepare.wait_event(product[i-2])
                dispatch(start)
                dispatch(start+1)
                ready[i].record()
            main.wait_event(ready[i])
            if i >= 2:
                main.wait_event(released[i-2])
            dispatch(start+2)
            product[i].record()
            with recover:
                recover.wait_event(product[i])
                dispatch(start+3)
                released[i].record()
        # The final kernel and both timing events are on the main stream.
        main.wait_event(released[-1])
        dispatch(-1)
    return run


def run(folder, output, control, variant):
    sys.path.insert(0,str(folder))
    import timing
    from timing import cp
    assert PINNED == {name:timing.digest(name) for name in PINNED}
    import cuda_trials
    plan = json.loads(Path("plan.json").read_text())
    steps = retarget(plan, Path("d2.cu").read_text())
    meta = timing.guard(12 if variant == "grouped" else 9)
    meta.update(n=N, sources=PINNED, scripts=pins(), original_bytes=sum(plan["buffers"].values()),
                extra_bytes=3*4*SLOT, control=control, variant=variant,
                relative_error_limit=LIMIT, cases=[], start=datetime.now(timezone.utc).isoformat())
    pool = {name:cp.empty(size//4,dtype="f4") for name,size in plan["buffers"].items()}
    a,b,out = [pool[k].reshape(N,N) for k in ("a","b","out")]
    original = cuda_trials.build("d2", plan["methods"]["d2"], pool)
    baseline = original if control == "d2" else cuda_trials.build("hs2", plan["methods"]["hs2"], pool)
    if variant == "grouped":
        import grouped_maps
        candidate = grouped_maps.build(plan,pool,meta)
    else:
        candidate = pipeline(steps, pool)
    methods = {control:baseline, variant:candidate}
    for seed in SEEDS:
        hashes = timing.generate(a,b,seed,"normal")
        case = pair.time_pair(methods,a,b,out,seed)
        # time_pair replays the candidate last. Compare every FP32 bit with
        # the serial frozen D2, independently of the full FP64 check.
        replay = out.copy()
        out.fill(cp.nan)
        original()
        if not cp.array_equal(replay.view("u4"),out.view("u4")):
            raise ArithmeticError("Pipelined result differs from serial D2")
        del replay
        case.update(hashes=hashes, identical_to_serial=True)
        meta["cases"].append(case)
        pair.report([case], control, variant)
    pair.report(meta["cases"], control, variant)
    meta["end"] = datetime.now(timezone.utc).isoformat()
    with output.open("x") as handle:
        json.dump(meta, handle, indent=2, allow_nan=False)
        handle.write("\n")


def check(file):
    record = json.loads(file.read_bytes())
    control = record["control"]
    variant = record["variant"]
    prior = HERE.parent / "repeat-hs2/cuda-dense/d2-pairs-10240-a6000.json"
    old = json.loads(prior.read_bytes())
    assert record["sources"] == PINNED == old["sources"] and record["scripts"] == pins()
    assert record["n"] == N and record["tf32"] is False and record["relative_error_limit"] == LIMIT
    assert record["original_bytes"] == 1993.25*2**20
    if variant == "grouped":
        import grouped_maps
        grouped_maps.check(record)
    else:
        assert variant == "pipeline" and record["extra_bytes"] == 432*2**20
    for seed,case,ref in zip(SEEDS,record["cases"],old["cases"],strict=True):
        pair.check_pair(case,control,variant,seed,record["limit_gib"])
        assert case["identical_to_serial"] and case["hashes"] == ref["hashes"]
        assert case["errors"][control] == ref["errors"][control]
        assert case["errors"][variant] == ref["errors"]["d2"]
    pair.report(record["cases"],control,variant)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output",type=Path)
    mode.add_argument("--check",type=Path)
    parser.add_argument("--plan",type=Path)
    parser.add_argument("--control",choices=("hs2","d2"),default="hs2")
    parser.add_argument("--variant",choices=("pipeline","grouped"),default="pipeline")
    args = parser.parse_args()
    if not __debug__ or (args.output and (not args.plan or args.output.exists())):
        parser.error("enable assertions, supply --plan and a fresh output path")
    with patch.object(pair.sm,"TOLERANCE",LIMIT):
        if args.check:
            check(args.check)
        else:
            plan_dir,output = args.plan.resolve(),args.output.resolve()
            with chdir(plan_dir):
                run(plan_dir,output,args.control,args.variant)
