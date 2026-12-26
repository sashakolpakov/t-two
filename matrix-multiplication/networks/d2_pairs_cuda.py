"""Dedicated original D2 and two-strip Strassen test on the frozen CUDA plans."""
import argparse
from contextlib import chdir
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

from dense_pairs_cuda import HERE, check_pair, report, sm, sources, time_pair

SEEDS = (20261222, 20261223)
LABELS = ("hs2", "d2")
LIMITS = {10240: 9, 20480: 24}
# The original D2 guard is looser than the illustrative harmonic accuracy target.
TOLERANCE = 2e-4


def pins():
    return sources() | {"d2_pairs_cuda.py": sha256(Path(__file__).read_bytes()).hexdigest()}


def run(folder, output):
    sys.path.insert(0, str(folder))
    import cuda_trials
    import timing
    from timing import cp
    plan = json.loads(Path("plan.json").read_text())
    n = int((plan["buffers"]["a"] // 4)**0.5)
    meta = timing.guard(LIMITS[n])
    files = ("cuda_trials.py", "d2.cu", "hs2.cu", "plan.json")
    meta.update(sources={p: timing.digest(p) for p in files}, pair_sources=pins(),
                n=n, relative_error_limit=TOLERANCE, cases=[])
    pool = {name: cp.empty(size//4, dtype="f4") for name, size in plan["buffers"].items()}
    a, b, out = [pool[m].reshape(n, n) for m in ("a", "b", "out")]
    methods = {m: cuda_trials.build(m, plan["methods"][m], pool) for m in LABELS}
    for seed in SEEDS:
        hashes = timing.generate(a, b, seed, "normal")
        case = time_pair(methods, a, b, out, seed)
        case["hashes"] = hashes
        meta["cases"].append(case)
        report([case], *LABELS)
    with output.open("x") as f:
        json.dump(meta, f, indent=2, allow_nan=False)
        f.write("\n")


def audit(folder):
    from live_cuda import export_checkout, verify_sources
    files = export_checkout()
    pinned = verify_sources(files)
    for n, limit in LIMITS.items():
        data = json.loads((folder / f"d2-pairs-{n}-a6000.json").read_text())
        assert data["n"] == n and data["device"] == "NVIDIA RTX A6000" and data["tf32"] is False
        assert data["limit_gib"] == limit and data["free_start"] >= (limit+3)*2**30
        assert data["relative_error_limit"] == TOLERANCE
        assert data["sources"] == pinned[n] and data["pair_sources"] == pins()
        for case, seed in zip(data["cases"], SEEDS, strict=True):
            path = (f"cuda-scaling/n{n}-{seed}.json" if n == 20480
                    else f"cuda-trials/a6000-0-{seed}.json")
            assert case["hashes"] == json.loads(files[path])["inputs"]
            prior = HERE.parent / "confirmation-trials" / f"confirmation-10240-{seed}.json"
            assert case["order"] == json.loads(prior.read_text())["order"]
            check_pair(case, *LABELS, seed, limit)
        print("Order", n)
        report(data["cases"], *LABELS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--check", type=Path, nargs="?", const=HERE, metavar="DIR")
    parser.add_argument("--plan", type=Path, help="extracted 10240 or 20480 plan directory")
    args = parser.parse_args()
    if not __debug__ or (args.output and (args.output.exists() or not args.plan)):
        parser.error("enable assertions, give --plan and choose a new output path")
    with patch.object(sm, "TOLERANCE", TOLERANCE):
        if args.check:
            audit(args.check)
        else:
            plan_dir, destination = args.plan.resolve(), args.output.resolve()
            with chdir(plan_dir):
                run(plan_dir, destination)
