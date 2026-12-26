"""Export or run the original FP32 D2, two-strip Strassen, and direct cuBLAS comparison.

Build once from the T-two checkout. The resulting .pyz needs only Python,
NumPy, CuPy and a compatible NVIDIA CUDA environment for a hardware run.
The packaged --check-plan is offline and needs only Python.
"""
import argparse
from hashlib import sha256
from io import BytesIO
from itertools import permutations
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo, is_zipfile


ORDERS = (10240, 20480, 30720, 40960)
SOURCES = ("cuda_trials.py", "plan.json", "d2.cu", "hs2.cu")
METHODS = ("d2", "hs2", "cublas")


def receipt_paths():
    for card in (0, 1):
        for seed in (20261222, 20261223, 20261224):
            yield 10240, f"cuda-trials/a6000-{card}-{seed}.json"
    for n, seed in ((20480,20261222), (20480,20261223), (30720,20261222),
                    (30720,20261226), (40960,20261225)):
        yield n, f"cuda-scaling/n{n}-{seed}.json"


def export_checkout():
    from contextlib import chdir
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    import cuda_large
    import cuda_scale
    import cuda_schedule
    files = {}
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        cuda_schedule.export(work)
        (work/"cuda_trials.py").write_bytes((root/"cuda_trials.py").read_bytes())
        with chdir(work):
            cuda_scale.scale(20480)
            cuda_scale.scale(30720)
            cuda_large.prepare()
        for n in ORDERS:
            directory = work if n == 10240 else work/str(n)
            for name in SOURCES:
                files[f"{n}/{name}"] = (directory/name).read_bytes()
    for _, name in receipt_paths():
        files[name] = (root/name).read_bytes()
    files["__main__.py"] = Path(__file__).read_bytes()
    return files


def verify_sources(files):
    pinned = {}
    for n in ORDERS:
        pinned[n] = {f:sha256(files[f"{n}/{f}"]).hexdigest() for f in SOURCES}
        plan = json.loads(files[f"{n}/plan.json"])
        if set(plan["methods"]) != {"hs2","d2"} or plan["buffers"]["out"] != 4*n*n:
            raise ValueError(f"Incorrect plan dimensions or methods at order {n}")
        for label, expected in (("d2",3990), ("hs2",686)):
            count = sum(stage["gemm"][0] for stage in plan["methods"][label] if "gemm" in stage)
            if count != expected:
                raise ValueError(f"Incorrect {label} leaf count at order {n}")
    for n, path in receipt_paths():
        archived = json.loads(files[path])
        if archived["n"] != n or archived["sources"] != pinned[n]:
            raise ValueError(f"Exported sources disagree with original receipt {path}")
    return pinned


def pack(files):
    buffer = BytesIO()
    # A fixed timestamp and stable entry ordering make the executable reproducible.
    buffer.write(b"#!/usr/bin/env python3\n")
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for name, content in sorted(files.items()):
            entry = ZipInfo(name, date_time=(1980,1,1,0,0,0))
            entry.compress_type = ZIP_DEFLATED
            archive.writestr(entry, content)
    return buffer.getvalue()


def publish(path, data, executable=False):
    # A same-directory exclusive link publishes only a complete file.
    with NamedTemporaryFile(dir=path.parent) as staging:
        staging.write(data)
        staging.flush()
        if executable:
            os.fchmod(staging.fileno(), 0o755)
        os.link(staging.name, path)


def comparisons(raw, n, seed, sources):
    if (raw["n"],raw["seed"],raw["tf32"],raw["sources"]) != (n,seed,False,sources):
        raise ValueError("The live receipt does not match the requested plan and settings")
    if sorted(map(tuple,raw["order"])) != sorted(permutations(METHODS)):
        raise ValueError("The receipt does not contain the six balanced method orders")
    errors = raw["relative_frobenius"]
    if set(errors) != set(METHODS) or not all(0 <= e < 2e-4 for e in errors.values()):
        raise ValueError("A full FP64 reference check failed")
    summary = {}
    for field, label in (("samples_ms","gpu"), ("wall_ms","wall")):
        times = raw[field]
        if set(times) != set(METHODS) or not all(
                len(v) == 6 and all(isfinite(t) and t > 0 for t in v) for v in times.values()):
            raise ValueError(f"Invalid paired {label} samples")
        summary[label] = {"median_ms":{method:median(times[method]) for method in METHODS}}
        for other in ("hs2","cublas"):
            savings = [100*(1-a/b) for a,b in zip(times["d2"],times[other])]
            summary[label][f"d2_vs_{other}"] = {
                "rounds":len(savings), "wins":sum(v > 0 for v in savings),
                "median_paired_saving_pct":median(savings)}
    return summary


def run(files, pinned, n, seed, output):
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in SOURCES:
            (work/name).write_bytes(files[f"{n}/{name}"])
        # The four emitted files are byte-for-byte the measured versions.
        env = os.environ.copy()
        env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        subprocess.run([sys.executable, "-B", "cuda_trials.py", str(seed), "raw.json"],
                       cwd=work, env=env, check=True)
        raw = json.loads((work/"raw.json").read_bytes())
        summary = comparisons(raw, n, seed, pinned[n])
        result = json.dumps({"raw":raw, "summary":summary}, indent=2, allow_nan=False)
        publish(output, (result+"\n").encode())
    for clock, entry in summary.items():
        for control in ("hs2","cublas"):
            value = entry[f"d2_vs_{control}"]
            print(f"{clock}: D2 vs {control}, {value['wins']}/6 wins, "
                  f"{value['median_paired_saving_pct']:+.2f}% median paired saving")
    print(f"Full live receipt: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--build", type=Path, metavar="PATH", help="create a portable .pyz")
    action.add_argument("--check-plan", action="store_true", help="verify all four exported plans offline")
    action.add_argument("--output", type=Path, metavar="PATH", help="run on CUDA and save a new live receipt")
    parser.add_argument("--order", type=int, choices=ORDERS, default=20480, help="live order (default 20480)")
    parser.add_argument("--seed", type=int, default=20261222, help="Gaussian input seed (default 20261222)")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("use a nonnegative seed")
    destination = args.output or args.build
    if destination and (destination.exists() or not destination.parent.is_dir()):
        parser.error("choose a new output path in an existing directory")
    artifact = Path(sys.argv[0])
    if is_zipfile(artifact):
        with ZipFile(artifact) as archive:
            files = {name:archive.read(name) for name in archive.namelist()}
    else:
        files = export_checkout()
    pinned = verify_sources(files)
    if args.build:
        publish(args.build, pack(files), executable=True)
        print(f"Wrote {args.build} ({args.build.stat().st_size:,} bytes)")
    elif args.check_plan:
        for n in ORDERS:
            buf = json.loads(files[f"{n}/plan.json"])["buffers"]
            print(f"{n}: D2 3990 leaves, HS2 686 leaves, direct cuBLAS once; "
                  f"shared plan buffers {sum(buf.values())/2**30:.2f} GiB before FP64 validation")
        print("Verified all four original source digests at each order against 11 archived receipts.")
    else:
        run(files, pinned, args.order, args.seed, args.output)


if __name__ == "__main__":
    main()
