"""Time one complete CUDA product per call, pairing just two schedules in a trial."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import perf_counter

import schedule as s
from schedule import bsr


def mult(cp, arrays, p):
    """One cuBLAS pointer batch per pass, in path order and then gate order."""
    width = p["half"] if p["gates"] == 7 else p["width"]
    groups = [step["slots"] for step in p["passes"]]
    if p["method"] == "direct" and len(groups[0]) == 1:
        a, b, out = (a[0] for a in arrays)
        return lambda: cp.matmul(a, b, out=out)
    if len(groups) == 1 or p["passes"][1]["add"]:
        # The existing launcher uses beta=0 then beta=1.
        return bsr.pointers(cp, arrays, groups, width, p["gates"])
    # Independent products use distinct slots even at a common destination.
    # Starting a separate list for each pass makes both use beta=0.
    assert len(groups) == 2
    first, second = [bsr.pointers(cp, arrays, [step], width, p["gates"]) for step in groups]

    def launch():
        first()
        second()
    return launch


def bind(cp, np, module, p, a, b, c, scratch):
    if p["method"] == "direct":
        return mult(cp, (a, b, c), p)
    k = p["half"]
    assert k*k % 256 == 0
    inputs = cp.asarray(p["sources"], dtype="i4")
    extra = cp.asarray(p["second"], dtype="i4")
    count = len(inputs)
    offset = count*7*k*k
    end = 2*offset + p["z_slots"]*7*k*k
    assert end*4 == s.counts(p)["workspace_bytes"] <= scratch.nbytes
    x, y, z = (view.reshape(-1, 7, k, k) for view in
               (scratch[:offset], scratch[offset:2*offset], scratch[2*offset:end]))
    prepare = module.get_function("prepare")
    recover = module.get_function("recover")
    batch = mult(cp, (x, y, z), p)
    kw = np.int32(k)
    pre = ((k*k//256, count), (256,), (a, b, x, y, inputs, kw))
    post = ((k*k//256, len(c)), (256,), (z, c, extra, kw))

    def run():
        prepare(*pre)
        batch()
        recover(*post)
    return run


def time_methods(cp, methods, order, check):
    # Two warmups, the first fully validated. Recheck a separate replay after timing.
    errors = {name: check(run) for name, run in methods.items()}
    for run in methods.values():
        run()
    start, end = cp.cuda.Event(), cp.cuda.Event()
    start.record()
    end.record()
    end.synchronize()
    gpu, wall = ({name: [] for name in methods} for _ in range(2))
    for row in order:
        for name in row:
            run = methods[name]
            begin = perf_counter()
            start.record()
            run()
            end.record()
            end.synchronize()
            wall[name].append(1000*(perf_counter()-begin))
            gpu[name].append(cp.cuda.get_elapsed_time(start, end))
    replay = {name: check(run) for name, run in methods.items()}
    if errors != replay:
        raise ArithmeticError("Replay changed the output hash or error")
    return dict(order=order, warmups=2, errors=errors, replay=replay, gpu_ms=gpu, wall_ms=wall)


def case(cp, np, module, q, w, seed, pair):
    free = cp.cuda.runtime.memGetInfo()[0]
    required = s.required_bytes(q, w, seed, pair)
    if free < required:
        raise MemoryError(f"Need {required/bsr.GIB:.2f} GiB free, found {free/bsr.GIB:.2f}")
    _, _, dest, groups = s.geometry(q, seed)
    plans = {method: s.plan(q, w, seed, method) for method in pair}
    counts = {method: s.counts(p) for method, p in plans.items()}
    hashes = {}

    def upload():
        for name, host in zip("ab", s.inputs(np, q, w, seed), strict=True):
            hashes[name] = s.digest(host)
            yield cp.asarray(host, blocking=True)
            del host

    a, b = upload()
    c = cp.empty((len(dest), w, w), dtype="f4")
    scratch = cp.empty(max(v["workspace_bytes"] for v in counts.values())//4, dtype="f4")
    methods = {m: bind(cp, np, module, plans[m], a, b, c, scratch) for m in pair}
    reference, norm = bsr.reference(cp, a, b, c, groups)
    if not 0 < norm < float("inf"):
        raise ArithmeticError("Invalid FP64 reference")

    def check(run):
        c.fill(cp.nan)
        scratch.fill(cp.nan)
        run()
        relative, peak = bsr.error(cp, c, reference, norm)
        if not (0 <= relative < s.LIMIT and 0 <= peak < float("inf")):
            raise ArithmeticError((relative, peak))
        return dict(relative_frobenius=relative, max_absolute=peak, sha256=bsr.digest(c))

    timed = time_methods(cp, methods, s.orders(seed, pair), check)
    return dict(q=q, width=w, n=q*w, seed=seed, control=pair[0], candidate=pair[1],
                inputs=hashes, counts=counts, entries=int(c.size), plan_sha256=s.plan_hash(plans),
                free_bytes_before=free, required_bytes=required, **timed)


def suite(output, dense, cycle):
    from audit import pins, summary
    import numpy as np
    import cupy as cp
    rt = cp.cuda.runtime
    handle = cp.cuda.device.get_cublas_handle()
    assert os.environ["CUPY_TF32"] == os.environ["NVIDIA_TF32_OVERRIDE"] == "0"
    report = dict(source_sha256=pins(), kernel_sha256=s.digest(s.kernel().encode()),
                  device=rt.getDeviceProperties(0)["name"].decode(),
                  card=os.environ.get("CUDA_VISIBLE_DEVICES"), driver=rt.driverGetVersion(),
                  runtime=rt.runtimeGetVersion(), cublas=cp.cuda.cublas.getVersion(handle),
                  cupy=cp.__version__, numpy=np.__version__, tf32=False, tolerance=s.LIMIT,
                  start=datetime.now(timezone.utc).isoformat(), dense=dense, cycle=cycle, cases=[])
    module = cp.RawModule(code=s.kernel(), options=("--fmad=false",))
    module.compile()
    for q, w, seed, pair in s.trials(dense, cycle):
        cp.get_default_memory_pool().free_all_blocks()
        report["cases"].append(case(cp, np, module, q, w, seed, pair))
        print("Validated", q, w, seed, *pair, flush=True)
    report["end"] = datetime.now(timezone.utc).isoformat()
    table = summary(report)
    output.mkdir()
    with (output/"raw.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    (output/"summary.csv").write_text(table)
    print(table, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--dense", type=int, nargs="*", default=list(s.DENSE))
    parser.add_argument("--cycle", type=int, nargs="*", default=list(s.CYCLE))
    options = parser.parse_args()
    widths = options.dense, options.cycle
    if not __debug__ or options.output.exists() or not options.output.parent.is_dir():
        parser.error("Enable assertions and choose a new directory under an existing parent")
    if (not any(widths) or any(len(a) != len(set(a)) for a in widths)
            or any(w < 32 or w % 32 or w > limit
                   for sizes, limit in zip(widths, (8192, 4096)) for w in sizes)):
        parser.error("Use distinct multiples of 32 through 8192 dense or 4096 cycle")
    suite(options.output, *widths)
