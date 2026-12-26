"""Pair the streamed weighted grid with direct paths or the cheapest signed depth."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

from audit_grid import TOLERANCE, bsr, counts, orders, pins, schedule, summarize, verify


def peak_rss():
    """Process high-water mark in bytes, including temporary plans and imported modules."""
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(v if sys.platform == "darwin" else 1024*v)


def direct(cp, a, b, c, groups):
    if len(groups) == 1:
        x, y, z = a[0], b[0], c[0]
        return lambda: cp.matmul(x, y, out=z), 0
    # Three GPU pointer vectors per pass. No floating-point workspace.
    run = bsr.pointers(cp, (a, b, c), groups, a.shape[-1], 1)
    return run, 3*8*sum(map(len, groups))


def validate(cp, run, c, reference, norm):
    c.fill(cp.nan)
    run()
    err2 = peak = 0.
    for block, target in zip(c, reference, strict=True):
        diff = block - target
        err2 += float(cp.linalg.norm(diff.ravel()))**2
        peak = max(peak, float(cp.max(cp.abs(diff))))
    relative = math.sqrt(err2)/norm
    if not (0 <= relative < TOLERANCE and math.isfinite(peak)):
        raise ArithmeticError(f"FP64 validation failed, relative {relative}, max {peak}")
    return dict(relative_frobenius=relative, max_absolute=peak, sha256=bsr.digest(c))


def time_pair(cp, methods, order, check):
    errors = {m: check(run) for m, run in methods.items()}
    for run in methods.values():
        run()
    start, end = cp.cuda.Event(), cp.cuda.Event()
    start.record()
    end.record()
    end.synchronize()
    gpu, wall = ({m: [] for m in methods} for _ in range(2))
    for names in order:
        for m in names:
            run = methods[m]
            t = perf_counter()
            start.record()
            run()
            end.record()
            end.synchronize()
            wall[m].append(1000*(perf_counter()-t))
            gpu[m].append(cp.cuda.get_elapsed_time(start, end))
    replay = {m: check(run) for m, run in methods.items()}
    if replay != errors:
        raise ArithmeticError("Replay changed the full-output digest or error")
    return dict(order=order, errors=errors, replay=replay, warmups=2, gpu_ms=gpu, wall_ms=wall)


def case(cp, np, stream, plan, data, seed):
    q, count, control = data["q"], data["counts"], data["control"]
    w = count["width"]
    left, right, dest, groups = schedule.geometry(q, seed)
    assert (len(left), len(right), len(dest), sum(map(len, groups))) == (
        count["active_a"], count["active_b"], count["outputs"], count["paths"])
    rt = cp.cuda.runtime
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    free, total = rt.memGetInfo()
    resident = 4*w*w*(len(left)+len(right)+len(dest))
    ref_bytes = 8*len(dest)*w*w
    if free < resident + ref_bytes + 6*8*w*w + bsr.GIB:
        raise MemoryError("Insufficient space for resident values and full FP64 reference")
    inputs = {}

    def upload():
        for label, x in zip("ab", schedule.inputs(np, q, w, seed), strict=True):
            inputs[label] = schedule.digest(x)
            yield cp.asarray(x, blocking=True)
            del x

    a, b = upload()
    c = cp.empty((len(dest), w, w), dtype=cp.float32)
    reference, norm = bsr.reference(cp, a, b, c, groups)
    if not 0 < norm < math.inf:
        raise ArithmeticError("Invalid reference norm")
    pool.free_all_blocks()
    methods, build_ms, workspace = {}, {}, {}
    for name in (control, "weighted"):
        t0 = perf_counter()
        if name == "weighted":
            fn, size = stream.build(cp, np, a, b, c, groups, plan)
        elif name == "signed":
            import signed
            fn, size = signed.build(cp, np, a, b, c, groups, count["depth"])
        else:
            fn, size = direct(cp, a, b, c, groups)
        cp.cuda.Stream.null.synchronize()
        build_ms[name] = 1000*(perf_counter()-t0)
        methods[name], workspace[name] = fn, int(size)
    free_after_build = rt.memGetInfo()[0]
    print(f"Seed {seed}, workspace bytes {workspace}, starting warmups", flush=True)

    def check(run):
        return validate(cp, run, c, reference, norm)

    timed = time_pair(cp, methods, orders(seed, control, data["rounds"]), check)
    return dict(seed=seed, inputs=inputs, entries=int(c.size), norm=norm, build_ms=build_ms,
                workspace_bytes=workspace, resident_bytes=resident, reference_bytes=ref_bytes,
                device_total_bytes=total, free_before_bytes=free, free_after_build_bytes=free_after_build,
                pool_bytes_after_replay=pool.total_bytes(), **timed)


def main(args):
    import numpy as np
    import cupy as cp
    import stream
    assert os.environ["NVIDIA_TF32_OVERRIDE"] == os.environ["CUPY_TF32"] == "0"
    rt = cp.cuda.runtime
    handle = cp.cuda.device.get_cublas_handle()
    data = dict(source_sha256=pins(args.control), q=args.q, t=args.t, leaf=args.leaf,
                control=args.control, candidate="weighted", rounds=args.rounds, seeds=args.seeds,
                counts=counts(args.q, args.t, args.leaf), tolerance=TOLERANCE, tf32=False,
                device=rt.getDeviceProperties(0)["name"].decode(), card=os.getenv("CUDA_VISIBLE_DEVICES"),
                driver=rt.driverGetVersion(), runtime=rt.runtimeGetVersion(), numpy=np.__version__,
                cupy=cp.__version__, cublas=cp.cuda.cublas.getVersion(handle),
                start=datetime.now(timezone.utc).isoformat(), cases=[])
    print(data["counts"], flush=True)
    data["host_peak_before_plan_bytes"] = peak_rss()
    before = perf_counter()
    plan = stream.plan(args.t)
    data["plan_ms"] = 1000*(perf_counter()-before)
    data["host_peak_after_plan_bytes"] = peak_rss()
    print(f"One host plan in {data['plan_ms']:.1f} ms", flush=True)
    for seed in args.seeds:
        data["cases"].append(case(cp, np, stream, plan, data, seed))
        print(f"Completed seed {seed}", flush=True)
    data.update(end=datetime.now(timezone.utc).isoformat(), host_peak_bytes=peak_rss())
    data["summary"] = summarize(data)
    verify(data)
    with args.output.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    print(data["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q", type=int, choices=[1, 16], default=1)
    parser.add_argument("--t", type=int, default=16)
    parser.add_argument("--leaf", type=int, default=4)
    parser.add_argument("--control", choices=["direct", "signed"], default="direct")
    parser.add_argument("--rounds", type=int, default=4, help="even number of paired rounds per seed")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(schedule.SEEDS))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or args.output.exists() or not args.output.parent.is_dir():
        parser.error("Enable assertions and supply a fresh output file")
    if args.t < 4 or args.t % 2 or args.leaf < 1 or args.rounds < 2 or args.rounds % 2:
        parser.error("Use even t >= 4, a positive leaf and a positive even round count")
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Choose distinct nonnegative seeds")
    main(args)
