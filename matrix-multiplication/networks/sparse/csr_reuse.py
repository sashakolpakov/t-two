"""Fixed support diagnostic on the two degree-six masks in csr_control.py.

CUDA_VISIBLE_DEVICES=1 python3 -B csr_reuse.py --output csr-reuse.json
python3 -B csr_reuse.py --check

The planned kernel overwrites values in a reusable CSR matrix. CuPy A @ B
constructs a new CSR matrix on each call. Input value updates, validation
and output disposal are excluded for both. The setup clock starts with
resident CSR operands and includes device-to-host indices, the CPU path
plan, uploads, output storage and synchronization. Kernel compilation is
reported separately. Results concern these particular fixed supports.
"""
import argparse
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import csr_control as control

HERE = Path(__file__).resolve().parent
N, D = control.N, control.DEGREE
REBUILDS = 3
METHODS = ("reuse", "fresh")
KERNEL = r"""
extern "C" __global__ void numeric(int nnz, const int* start,
    const int* ia, const int* ib, const float* a, const float* b, float* c) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= nnz) return;
    float sum = 0;
    for (int p = start[i]; p < start[i+1]; ++p) sum += a[ia[p]] * b[ib[p]];
    c[i] = sum;
}
"""


def matrices(seed):
    a, b = control.inputs(seed)
    rng = np.random.Generator(np.random.PCG64(seed + 1))
    changed = tuple((cols, rng.random(v.shape, dtype="f4") + np.float32(.5))
                    for cols, v in (a, b))
    return (a, b), changed


def plan(ap, aj, bp, bj):
    """Exploit exactly D entries per row in each factor, grouping paths by output."""
    if not all(np.all(np.diff(ptr) == D) for ptr in (ap, bp)):
        raise ValueError("This diagnostic specializes to the recorded row degrees")
    # For each row, enumerate its D**2 paths and sort them by destination.
    ia = np.repeat(np.arange(len(aj), dtype="i4"), D)
    ib = (bp[aj, None] + np.arange(D, dtype="i4")).ravel()
    cols = bj[ib].reshape(N, D*D)
    order = cols.argsort(axis=1, kind="stable")
    dest = np.take_along_axis(cols, order, axis=1)
    first = np.ones_like(dest, dtype=bool)
    first[:, 1:] = dest[:, 1:] != dest[:, :-1]
    ptr = np.r_[np.int32(0), np.cumsum(first.sum(axis=1), dtype="i4")]
    starts = np.r_[np.flatnonzero(first), first.size].astype("i4")
    perm = (order + np.arange(N)[:, None] * D**2).ravel()
    return ptr, dest[first], starts, ia[perm], ib[perm]


def setup(cp, sparse, kernel, a, b):
    sync = cp.cuda.Stream.null.synchronize
    sync()
    t0 = perf_counter()
    indices = (a.indptr.get(), a.indices.get(), b.indptr.get(), b.indices.get())
    t1 = perf_counter()
    host = plan(*indices)
    t2 = perf_counter()
    ptr, col, start, ia, ib = map(cp.asarray, host)
    out = sparse.csr_matrix((cp.empty(len(col), "f4"), col, ptr), shape=(N, N))
    grid = ((len(col)+255)//256,)
    args = (np.int32(len(col)), start, ia, ib, a.data, b.data, out.data)

    def numeric():
        kernel(grid, (256,), args)
        return out

    sync()
    t3 = perf_counter()
    costs = dict(download=(t1-t0)*1e3, plan=(t2-t1)*1e3, upload_and_output=(t3-t2)*1e3,
                 total=(t3-t0)*1e3)
    return numeric, out, costs


def check(out, reference):
    if out.format != "csr" or out.shape != (N, N) or out.dtype != np.float32:
        raise ValueError("Full FP32 CSR output required")
    _, keys, expected = reference
    ptr, cols, values = out.indptr.get(), out.indices.get(), out.data.get()
    actual = np.repeat(np.arange(N, dtype="i8"), np.diff(ptr))*N + cols
    order = actual.argsort(kind="stable")
    if not np.array_equal(actual[order], keys):
        raise ArithmeticError("Incorrect sparse support")
    delta = values[order].astype("f8") - expected
    if not np.all(np.abs(delta) <= 1e-5*expected):
        raise ArithmeticError("Incorrect FP32 product")
    return dict(checked_entries=len(keys), support_matches=True,
                relative_frobenius=float(np.sqrt(np.sum(delta**2)/np.sum(expected**2))),
                max_entry_relative=float(np.max(np.abs(delta)/expected)))


def measure(cp, sparse, kernel, seed):
    variants = matrices(seed)
    refs = [control.reference(seed, *v) for v in variants]
    def upload(matrix):
        cols, values = matrix
        return sparse.csr_matrix((cp.asarray(values.ravel()), cp.asarray(cols.ravel()),
                                  cp.arange(0, cols.size+1, D, dtype="i4")), shape=(N, N))

    a, b = map(upload, variants[0])
    costs = []
    for i in range(REBUILDS):
        run, out, times = setup(cp, sparse, kernel, a, b)
        costs.append(times)
        if i+1 < REBUILDS:
            del run, out
    methods = dict(reuse=run, fresh=lambda: a @ b)
    start, end = cp.cuda.Event(), cp.cuda.Event()
    sync = cp.cuda.Stream.null.synchronize
    start.record()
    end.record()
    sync()
    for _ in range(control.WARMUPS):
        for method in methods.values():
            result = method()
            sync()
            del result

    rounds = []
    for r in range(control.ROUNDS):
        # Each value set is seen equally often in both method orders.
        variant = r % 2
        for mat, (_, values) in zip((a, b), variants[variant]):
            mat.data.set(values.ravel())
        out.data.fill(cp.nan)
        sync()
        order = METHODS if (r//2)%2 == 0 else METHODS[::-1]
        calls, results = {}, {}
        for label in order:
            method = methods[label]
            t = perf_counter()
            start.record()
            result = method()
            end.record()
            end.synchronize()
            wall = (perf_counter()-t)*1e3
            calls[label] = dict(gpu_ms=cp.cuda.get_elapsed_time(start, end), wall_ms=wall)
            results[label] = result
            del result
        for label in order:
            calls[label]["validation"] = check(results[label], refs[variant])
        del results
        rounds.append(dict(variant=variant, order=list(order), calls=calls))
    return dict(seed=seed, input_stats=[ref[0] for ref in refs],
                path_indices_bytes=4*(2*refs[0][0]["paths"]+len(out.data)+1),
                csr_output_bytes=out.indptr.nbytes+out.indices.nbytes+out.data.nbytes,
                setup_wall_ms=costs, rounds=rounds)


def settings():
    return dict(n=N, degree=D, seeds=list(control.SEEDS), replacement_seed_offset=1,
                warmups_per_method=control.WARMUPS, rounds=control.ROUNDS, plan_builds=REBUILDS,
                sources={p.name:sha256(p.read_bytes()).hexdigest() for p in
                         (Path(__file__), Path(control.__file__))})


def audit(data):
    if data["settings"] != settings() or not __debug__:
        raise ValueError("Enable assertions and use the original source files")
    for seed, case in zip(control.SEEDS, data["cases"], strict=True):
        variants = matrices(seed)
        assert case["seed"] == seed
        assert len(case["setup_wall_ms"]) == REBUILDS and len(case["rounds"]) == control.ROUNDS
        for times in case["setup_wall_ms"]:
            assert all(isfinite(v) and v > 0 for v in times.values())
            assert abs(sum(times.values()) - 2*times["total"]) < 1e-9
        ptr = np.arange(0, N*D+1, D, dtype="i4")
        cp, cj, starts, ia, ib = plan(ptr, variants[0][0][0].ravel(), ptr, variants[0][1][0].ravel())
        keys = np.repeat(np.arange(N, dtype="i8"), np.diff(cp))*N + cj
        assert case["path_indices_bytes"] == starts.nbytes + ia.nbytes + ib.nbytes
        assert case["csr_output_bytes"] == cp.nbytes + 2*cj.nbytes
        for inputs, recorded in zip(variants, case["input_stats"], strict=True):
            stats, expected, values = control.reference(seed, *inputs)
            assert stats == recorded and np.array_equal(keys, expected)
            x, y = (v.astype("f8").ravel() for _, v in inputs)
            assert np.array_equal(np.add.reduceat(x[ia]*y[ib], starts[:-1]), values)
        for r, row in enumerate(case["rounds"]):
            assert row["variant"] == r % 2 and row["order"] == list(METHODS if (r//2)%2 == 0 else METHODS[::-1])
            for label in METHODS:
                call = row["calls"][label]
                assert all(0 < call[key] < float("inf") for key in ("gpu_ms", "wall_ms"))
                error = call["validation"]
                assert error["checked_entries"] == len(keys) and error["support_matches"]
                assert 0 <= error["relative_frobenius"] <= 1e-5 and 0 <= error["max_entry_relative"] <= 1e-5
        print(seed, "setup wall ms", median(c["total"] for c in case["setup_wall_ms"]))
        for label in METHODS:
            calls = [row["calls"][label] for row in case["rounds"]]
            print(label, "median GPU / wall ms", *(median(c[k] for c in calls) for k in ("gpu_ms", "wall_ms")),
                  "max error", max(c["validation"]["relative_frobenius"] for c in calls))


def run():
    os.environ.update(NVIDIA_TF32_OVERRIDE="0", CUPY_TF32="0")
    import cupy as cp
    from cupyx.scipy import sparse
    env = dict(device=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
               gpu=os.getenv("CUDA_VISIBLE_DEVICES"), cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
               cuda_driver=cp.cuda.runtime.driverGetVersion(), cupy=cp.__version__,
               numpy=np.__version__, tf32=False)
    cp.cuda.Stream.null.synchronize()
    t = perf_counter()
    kernel = cp.RawKernel(KERNEL, "numeric")
    kernel.compile()
    cp.cuda.Stream.null.synchronize()
    compile_ms = (perf_counter()-t)*1e3
    return dict(settings=settings(), environment=env, kernel_compile_or_load_wall_ms=compile_ms,
                cases=[measure(cp, sparse, kernel, seed) for seed in control.SEEDS])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", type=Path, nargs="?", const=HERE/"csr-reuse.json")
    mode.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not __debug__ or (args.output and args.output.exists()):
        parser.error("enable assertions and choose a new output file")
    data = json.loads(args.check.read_text()) if args.check else run()
    audit(data)
    if args.output:
        with args.output.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
