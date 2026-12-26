"""Run the packaged FP32 matrix multiplication trials on one CUDA device.

The output directory must be new. Each size runs in a separate process.
After all sizes finish, read summary.csv or stages.csv alongside the raw JSON.
Use --dry-run to inspect the plans without a CUDA installation or writing files.
"""
import argparse
from contextlib import chdir
import csv
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
NETWORKS = ROOT / "networks"
REPEAT = NETWORKS / "repeat-hs2"
ORDERS = (10240, 20480)
SWEEP_GIB = {10240: 8, 20480: 22, 30720: 42, 40960: 42}
SUITES = {"pairs": ORDERS, "sweep": tuple(SWEEP_GIB), "masks": ORDERS,
          "warmup": (10240,), "stages": ORDERS}
GIB = 1 << 30
SEEDS = (20261222, 20261223)


def memory(suite, n):
    # Free device memory, then host memory. The 40960 reference alone
    # needs 12.5 GiB on the host. The 30720 reference stays on the device.
    gpu = SWEEP_GIB[n] if suite == "sweep" else {10240: 12, 20480: 27}[n]
    return gpu, 16 if n == 40960 else 1


def host_free():
    """Estimate available memory on Linux, including a container's cgroup v2 limit."""
    limits = []
    info = Path("/proc/meminfo")
    if info.is_file():
        for line in info.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                limits.append(int(line.split()[1]) * 1024)
    group = Path("/sys/fs/cgroup")
    if (group / "memory.max").is_file() and (group / "memory.current").is_file():
        limit = (group / "memory.max").read_text().strip()
        if limit != "max":
            limits.append(int(limit) - int((group / "memory.current").read_text()))
    if not limits and hasattr(os, "sysconf") and "SC_AVPHYS_PAGES" in os.sysconf_names:
        limits.append(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    return min(limits, default=None)


def preflight(suite, n):
    folder = ROOT / "plans" / str(n)
    for path in (folder / "plan.json", folder / "cuda_trials.py", folder / "hs2.cu", folder / "d2.cu"):
        if not path.is_file():
            raise SystemExit(f"Missing exported plan file {path}")
    plan = json.loads((folder / "plan.json").read_text())
    if any(plan["buffers"][key] != n*n*4 for key in ("a", "b", "out")):
        raise SystemExit(f"Incorrect plan dimensions for {n}")
    for label, count in (("d2", 3990), ("hs2", 686)):
        if sum(s["gemm"][0] for s in plan["methods"][label] if "gemm" in s) != count:
            raise SystemExit(f"Incorrect {label} product count at {n}")
    if suite != "sweep":
        files = [NETWORKS / (name + ".py") for name in (
            "timing", "masked_pairs_cuda", "d2_pairs_cuda", "dense_pairs_cuda",
            "hexagon_masks", "hexagon_masks_cuda", "structured_cuda", "structured_metal",
            "structured_cubes", "order_three_cubature")]
        files.append(ROOT / "check.py")
        if suite in ("warmup", "stages"):
            files.append(REPEAT / f"{suite}_cuda.py")
        for path in files:
            if not path.is_file():
                raise SystemExit(f"Missing benchmark source {path}")
    gpu, host = memory(suite, n)
    print(f"{suite} {n}: {sum(plan['buffers'].values())/GIB:.2f} GiB plan, "
          f"requires {gpu} GiB free on GPU and {host} GiB on host", flush=True)


def report(path, suite):
    data = json.loads(path.read_text())
    print(f"Saved {path}", flush=True)
    if suite == "stages":
        for label, stages in data["groups"].items():
            rows = [row for case in data["cases"] for row in case["launch_ms"][label]]
            for kind in ("prepare", "multiply", "recover"):
                times = [sum(t for s, t in zip(stages, row, strict=True) if s == kind) for row in rows]
                print(f"  {label} {kind}: {median(times):.3f} ms")
        return
    cases = data.get("cases", [data])
    candidate = "structured" if suite == "masks" else "d2"
    controls = ("hs2", "cublas") if suite == "sweep" else ("hs2",)
    for clock in (("samples_ms" if suite == "sweep" else "gpu_ms"), "wall_ms"):
        times = {label: [v for row in cases for v in row[clock][label]]
                 for label in (candidate, *controls)}
        if not all(isfinite(t) and t > 0 for values in times.values() for t in values):
            raise ValueError(f"Invalid {clock} in {path.name}")
        for control in controls:
            savings = [100*(1-x/y) for x, y in zip(times[candidate], times[control], strict=True)]
            print(f"  {clock} {candidate} {median(times[candidate]):.3f} vs "
                  f"{control} {median(times[control]):.3f} ms, {median(savings):+.2f}% saved, "
                  f"{sum(s > 0 for s in savings)}/{len(savings)} wins", flush=True)


def stage_rows(data):
    # Sum the launch times within a round. Subtract matched totals before
    # taking medians, as in the archived Gaussian stage measurements.
    methods = {"hs2": [], "d2": []}
    for case in data["cases"]:
        for method, rows in methods.items():
            for samples in case["launch_ms"][method]:
                row = dict.fromkeys(("prepare", "multiply", "recover"), 0.0)
                for group, t in zip(data["groups"][method], samples, strict=True):
                    row[group] += t
                row["maps"] = row["prepare"] + row["recover"]
                row["total"] = sum(samples)
                rows.append(row)
    methods["d2_minus_hs2"] = [
        {key: d[key] - h[key] for key in d}
        for d, h in zip(methods["d2"], methods["hs2"], strict=True)
    ]
    for method, rows in methods.items():
        values = {key: round(median(r[key] for r in rows), 6) for key in rows[0]}
        yield dict(order=data["n"], method=method, **values)


def summary_rows(records, suite):
    # Masked runs store one seed per file. Dense pairs store both in one file.
    groups = {}
    products = {None: "GG", "general": "TG", "upper": "TU", "tridiagonal": "TT"}
    for name, data in records:
        key = data["device"], data["n"], products[data.get("mask")]
        group = groups.setdefault(key, [])
        group.extend((name, case) for case in data.get("cases", [data]))
    candidate = "structured" if suite == "masks" else "d2"
    controls = ("hs2", "cublas") if suite == "sweep" else ("hs2",)
    gpu_key = "samples_ms" if suite == "sweep" else "gpu_ms"
    for (device, n, product), group in groups.items():
        subsets = [[entry] for entry in group]
        if len(group) > 1:
            subsets.append(group)
        for subset in subsets:
            cases = [case for _, case in subset]
            for control in controls:
                row = dict(device=device, suite=suite, order=n, product=product,
                           candidate=candidate, control=control,
                           seed=cases[0]["seed"] if len(cases) == 1 else "pooled",
                           rounds=sum(len(case["order"]) for case in cases))
                for clock, field in (("gpu", gpu_key), ("wall", "wall_ms")):
                    pairs = [(x, y) for case in cases for x, y in zip(
                        case[field][candidate], case[field][control], strict=True)]
                    if len(pairs) != row["rounds"]:
                        raise ValueError(f"Incomplete {clock} measurements at {n}")
                    row[clock+"_candidate_ms"] = round(median(x for x, y in pairs), 6)
                    row[clock+"_control_ms"] = round(median(y for x, y in pairs), 6)
                    row[clock+"_saved_ms"] = round(median(y-x for x, y in pairs), 6)
                    row[clock+"_saved_pct"] = round(median(100*(1-x/y) for x, y in pairs), 6)
                    row[clock+"_wins"] = sum(x < y for x, y in pairs)
                for role, label in (("candidate", candidate), ("control", control)):
                    row[role+"_error"] = max(
                        case["relative_frobenius"][label] if suite == "sweep"
                        else case["errors"][label]["relative"] for case in cases)
                row["source_files"] = " ".join(dict.fromkeys(name for name, _ in subset))
                yield row


def write_summary(output, suite):
    records = [(p.name, json.loads(p.read_text())) for p in sorted(output.glob("*.json"))]
    if suite == "stages":
        path = output / "stages.csv"
        rows = [row for _, data in records for row in stage_rows(data)]
    else:
        path = output / "summary.csv"
        rows = list(summary_rows(records, suite))
    if not rows:
        raise ValueError("No measurements to summarize")
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}", flush=True)


def worker(suite, n, seeds, output):
    """Run the unmodified plan functions after selecting one device and one order."""
    folder = ROOT / "plans" / str(n)
    required, host = memory(suite, n)
    available = host_free()
    if available is None and n == 40960:
        raise SystemExit("Cannot determine available host RAM for the 12.5 GiB FP64 reference")
    if available is not None and available < host * GIB:
        raise SystemExit(f"Need {host} GiB free on the host for {n}, found {available/GIB:.2f}")
    # Avoid shadowing NVIDIA's cuda Python package with this launcher.
    sys.path[:] = [p for p in sys.path if Path(p).resolve() != ROOT]
    sys.path[:0] = [str(folder), str(NETWORKS), str(REPEAT)]
    try:
        import cupy as cp
        import numpy
    except ImportError as exc:
        raise SystemExit(f"Install NumPy and CuPy for the CUDA runtime first. {exc}") from exc
    free, total = cp.cuda.runtime.memGetInfo()
    model = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    print(f"{model} GPU {os.environ['CUDA_VISIBLE_DEVICES']}: {free/GIB:.2f}/{total/GIB:.2f} GiB free, "
          f"CuPy {cp.__version__}, NumPy {numpy.__version__}", flush=True)
    if free < required * GIB:
        raise SystemExit(f"Need {required} GiB free on the GPU for {suite} at {n}")
    with chdir(folder):
        if suite == "sweep":
            import cuda_trials
            path = output / f"n{n}-{seeds[0]}.json"
            cuda_trials.run(seeds[0], path)
        elif suite == "stages":
            import stages_cuda
            path = output / f"stages-{n}.json"
            with patch.object(stages_cuda, "SEEDS", seeds):
                stages_cuda.run(folder, path)
        elif suite == "masks":
            import masked_pairs_cuda as masks
            for seed in seeds:
                for mask in masks.MASKS:
                    path = output / f"{n}-{mask}-{seed}-hs2.json"
                    masks.run(folder, mask, seed, path, "hs2")
                    report(path, suite)
            return
        else:
            import d2_pairs_cuda as pairs
            with patch.object(pairs.sm, "TOLERANCE", pairs.TOLERANCE), patch.object(pairs, "SEEDS", seeds):
                if suite == "warmup":
                    import warmup_cuda
                    path = output / "cuda-warmup-10240.json"
                    warmup_cuda.measure(folder, path)
                else:
                    path = output / f"d2-pairs-{n}-a6000.json"
                    pairs.run(folder, path)
    report(path, suite)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new directory for raw JSON records")
    parser.add_argument("--suite", choices=SUITES, default="pairs",
                        help="pairs (default) D2/HS2, sweep adds direct cuBLAS, masks compares three "
                             "structured products to HS2, warmup adds five untimed calls, stages profiles launches")
    parser.add_argument("--orders", nargs="+", type=int, help="default 10240 20480, warmup only 10240, "
                        "sweep also includes 30720 40960")
    parser.add_argument("--seed", type=int, help="select one seed instead of 20261222 and 20261223 "
                        "(sweep uses one seed, default 20261227)")
    parser.add_argument("--gpu", type=int, help="physical device index, defaults to first visible device")
    parser.add_argument("--dry-run", action="store_true", help="inspect plans only, no GPU or writes")
    args = parser.parse_args()
    supported = SUITES[args.suite]
    orders = args.orders or supported
    if not __debug__:
        parser.error("run without -O so benchmark assertions are enabled")
    if len(set(orders)) != len(orders) or not set(orders) <= set(supported):
        parser.error(f"{args.suite} takes unique orders from {supported}")
    if any(x is not None and x < 0 for x in (args.gpu, args.seed)):
        parser.error("use nonnegative GPU and seed numbers")
    seeds = (args.seed,) if args.seed is not None else ((20261227,) if args.suite == "sweep" else SEEDS)
    output = args.output.resolve()
    if output.exists() or args.output.is_symlink():
        parser.error("choose a new output directory")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    gpu = visible if args.gpu is None else str(args.gpu)
    print(f"GPU {gpu}, seeds {seeds}, output {output}", flush=True)
    for n in orders:
        preflight(args.suite, n)
    if args.dry_run:
        return
    output.mkdir(parents=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, NVIDIA_TF32_OVERRIDE="0", CUPY_TF32="0",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for n in orders:
        # Fresh interpreter per order keeps plan-specific imports and memory pools separate.
        result = subprocess.run([sys.executable, "-B", "-u", str(Path(__file__).resolve()),
                                 "_order", args.suite, str(n), json.dumps(seeds), str(output)],
                                cwd=ROOT / "plans" / str(n), env=env)
        if result.returncode:
            raise SystemExit(result.returncode)
    write_summary(output, args.suite)


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "_order":
        worker(sys.argv[2], int(sys.argv[3]), tuple(json.loads(sys.argv[4])), Path(sys.argv[5]))
    else:
        main()
