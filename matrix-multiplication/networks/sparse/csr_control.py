"""A scalar sparse control for a block-cube packing study.

CUDA run: CUDA_VISIBLE_DEVICES=1 python3 -B csr_control.py --output csr-control.json
Offline replay of support counts, input digests and timing summaries:
    python3 -B csr_control.py --check
Only NumPy is required for the offline checks. The run also uses CuPy and cuSPARSE.
"""
import argparse
from hashlib import sha256
import json
from math import comb, isfinite
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
N, DEGREE = 8192, 6
SEEDS = (81411, 81413)
WARMUPS, ROUNDS = 3, 12


def inputs(seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    def matrix():
        # Independent uniform supports, no replacement within one row.
        cols = np.empty((N, DEGREE), dtype=np.int32)
        for row in cols:
            row[:] = np.sort(rng.choice(N, DEGREE, replace=False))
        # Positive FP32 values keep every reachable output structurally nonzero.
        return cols, rng.random(cols.shape, dtype=np.float32) + np.float32(0.5)
    return matrix(), matrix()


def cubes(a, b):
    # For inner vertices h < k, count the rows containing both in A and
    # the columns common to rows h and k in B. Each choice of two of
    # each gives one distinct 2 x 2 x 2 cube with this inner pair.
    left, right = np.triu_indices(DEGREE, k=1)
    pairs, counts = np.unique(a[:, left]*N + a[:, right], return_counts=True)
    multiple = counts >= 2
    count = 0
    for pair, rows in zip(pairs[multiple], counts[multiple]):
        h, k = divmod(int(pair), N)
        cols = len(np.intersect1d(b[h], b[k], assume_unique=True))
        count += comb(int(rows), 2) * comb(cols, 2)
    return int(multiple.sum()), count


def reference(seed, a, b):
    # Independently enumerate every scalar path, sort by output coordinate,
    # and sum in FP64. Storage is linear in the number of paths.
    h, x = a
    j, y = b
    keys = (np.arange(N, dtype=np.int64)[:, None, None]*N + j[h]).ravel()
    products = (x.astype("f8")[:, :, None] * y[h].astype("f8")).ravel()
    order = keys.argsort(kind="stable")
    positions, starts = np.unique(keys[order], return_index=True)
    values = np.add.reduceat(products[order], starts)
    repeated, available = cubes(h, j)
    stats = dict(seed=seed, paths=len(keys), left_nnz=h.size, right_nnz=j.size,
                 output_nnz=len(positions), inner_pairs_with_two_or_more_rows=repeated,
                 candidate_cubes=available, output_support_sha256=sha256(positions).hexdigest(),
                 input_sha256={name: sha256(v).hexdigest() for name, v in
                               zip(("a_indices", "a_data", "b_indices", "b_data"), (h, x, j, y))})
    return stats, positions, values


def measure(cp, sparse, seed):
    a, b = inputs(seed)
    stats, positions, values = reference(seed, a, b)
    def upload(matrix):
        cols, data = matrix
        arrays = (cp.asarray(data.ravel()), cp.asarray(cols.ravel()),
                  cp.arange(0, cols.size + 1, DEGREE, dtype=cp.int32))
        return sparse.csr_matrix(arrays, shape=(N, N))

    def check(out):
        if out.format != "csr" or out.shape != (N, N) or out.dtype != np.float32:
            raise ValueError("Expected an FP32 CSR product")
        ptr, cols, val = out.indptr.get(), out.indices.get(), out.data.get()
        keys = np.repeat(np.arange(N, dtype=np.int64), np.diff(ptr))*N + cols
        perm = keys.argsort(kind="stable")
        if not np.array_equal(keys[perm], positions):
            raise ValueError("CSR support differs from independent path enumeration")
        delta = val[perm].astype("f8") - values
        relative = float(np.sqrt(np.sum(delta**2)/np.sum(values**2)))
        if not np.all(np.abs(delta) <= 1e-5*values):
            raise ArithmeticError("An FP32 value exceeds the entrywise relative error guard")
        return dict(checked_entries=len(keys), support_matches=True, relative_frobenius=relative,
                    max_absolute=float(np.max(np.abs(delta))),
                    max_entry_relative=float(np.max(np.abs(delta)/values)))

    left, right = upload(a), upload(b)
    stream = cp.cuda.Stream.null
    start, end = cp.cuda.Event(), cp.cuda.Event()
    for _ in range(WARMUPS):
        result = left @ right
        stream.synchronize()
    before = check(result)
    del result
    stream.synchronize()
    gpu, wall = [], []
    for i in range(ROUNDS):
        t = perf_counter()
        start.record()
        result = left @ right  # includes sparse result construction on each call
        end.record()
        end.synchronize()
        wall.append((perf_counter()-t)*1000)
        gpu.append(cp.cuda.get_elapsed_time(start, end))
        if i+1 < ROUNDS:
            del result
    return dict(**stats, warmup_check=before, final_check=check(result),
                gpu_ms=gpu, wall_ms=wall, gpu_median_ms=median(gpu), wall_median_ms=median(wall))


def settings():
    return dict(order=N, degree=DEGREE, warmups=WARMUPS, rounds=ROUNDS,
                script_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


def audit(data):
    if data["settings"] != settings():
        raise ValueError("Mismatched settings or source")
    for seed, row in zip(SEEDS, data["cases"], strict=True):
        stats, _, _ = reference(seed, *inputs(seed))
        if any(row[k] != value for k, value in stats.items()):
            raise ValueError("Mismatched masks or path counts")
        for check in (row["warmup_check"], row["final_check"]):
            if not (check["support_matches"] and check["checked_entries"] == row["output_nnz"]
                    and 0 <= check["max_entry_relative"] <= 1e-5
                    and 0 <= check["relative_frobenius"] <= 1e-5 and isfinite(check["max_absolute"])):
                raise ValueError("Failed recorded support or accuracy checks")
        for clock in ("gpu", "wall"):
            times = row[clock+"_ms"]
            if (len(times) != ROUNDS or not all(isfinite(t) and t > 0 for t in times)
                    or median(times) != row[clock+"_median_ms"]):
                raise ValueError("Invalid timings")
        print(seed, row["paths"], "paths,", row["output_nnz"], "output nnz,",
              row["candidate_cubes"], "cubes, GPU/wall ms", row["gpu_median_ms"], row["wall_median_ms"])


def run():
    os.environ.update(NVIDIA_TF32_OVERRIDE="0", CUPY_TF32="0")
    import cupy as cp
    from cupyx.scipy import sparse
    from importlib.metadata import version, PackageNotFoundError
    runtime = cp.cuda.runtime.runtimeGetVersion()
    try:
        cusparse = version(f"nvidia-cusparse-cu{runtime//1000}")
    except PackageNotFoundError:
        cusparse = None
    env = dict(device=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
               gpu=os.getenv("CUDA_VISIBLE_DEVICES"), cuda_runtime=runtime,
               cuda_driver=cp.cuda.runtime.driverGetVersion(), cusparse_package=cusparse,
               cupy=cp.__version__, numpy=np.__version__, tf32=False)
    return dict(settings=settings(), environment=env, cases=[measure(cp, sparse, s) for s in SEEDS])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", type=Path, nargs="?", const=HERE / "csr-control.json")
    mode.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.check:
        audit(json.loads(args.check.read_text()))
    else:
        if args.output.exists():
            parser.error("choose a new output file")
        result = run()
        audit(result)
        with args.output.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
