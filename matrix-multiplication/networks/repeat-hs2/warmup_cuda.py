"""Repeat the frozen 10,240 CUDA pair with five additional synchronized warm-ups.

From matrix-multiplication/networks/repeat-hs2 on the CUDA host, run
    CUDA_VISIBLE_DEVICES=0 nice -n 15 python3 -B warmup_cuda.py --plan /path/to/10240 --output cuda-warmup-10240.json
From this directory in the checkout with NumPy installed, run
    python3 -B warmup_cuda.py --check
The audit also checks the separate one-warm-up repeats in cuda-dense/.
"""
import argparse
from contextlib import chdir
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import d2_pairs_cuda as baseline
import dense_pairs_cuda as paired

EXTRA = 5
N = 10240


def metadata():
    return dict(script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                extra_warmups_per_method=EXTRA, synchronize_after_each=True,
                placement="after checked warm-ups, before paired rounds")


def measure(folder, output):
    import timing
    original_orders = paired.orders
    traces = {}

    def extra_warmups(methods, seed):
        # time_pair calls orders once, after validation and synchronization.
        assert seed not in traces and tuple(methods) == baseline.LABELS
        trace = traces[seed] = []
        for _ in range(EXTRA):
            for label, run in methods.items():
                run()
                timing.cp.cuda.Stream.null.synchronize()
                trace.append(label)
        return original_orders(methods, seed)

    if json.loads((folder / "plan.json").read_text())["buffers"]["out"] != 4*N*N:
        raise ValueError("Expected the 10,240 plan")
    with TemporaryDirectory(dir=output.parent) as tmp, chdir(folder):
        raw = Path(tmp) / "run.json"
        with patch.object(paired, "orders", extra_warmups):
            baseline.run(folder, raw)
        result = json.loads(raw.read_text())
    result["diagnostic"] = metadata()
    for case in result["cases"]:
        case["additional_untimed_calls"] = traces[case["seed"]]
        case["total_warmups_per_method"] = case["warmups"] + EXTRA
    with output.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


def summarize(data, label):
    print(label)
    for field in ("gpu_ms", "wall_ms"):
        rows = [(case["seed"], i+1, order[0], case[field]["d2"][i], case[field]["hs2"][i])
                for case in data["cases"] for i, order in enumerate(case["order"])]
        print(f"{field}: D2 median, HS2 median, median paired time saving, D2 wins")
        def show(name, subset):
            ratios = [100*(1-d/h) for _, _, _, d, h in subset]
            print(f"  {name:22} {median(row[3] for row in subset):8.3f} "
                  f"{median(row[4] for row in subset):8.3f} {median(ratios):+7.3f}% "
                  f"{sum(r > 0 for r in ratios)}/{len(ratios)}")
        show("all", rows)
        show("first", [r for r in rows if r[1] == 1])
        show("rounds 2-8", [r for r in rows if r[1] > 1])
        for first in ("d2", "hs2"):
            show(first+" first", [r for r in rows if r[2] == first])
        for seed in baseline.SEEDS:
            show(f"{seed} first", [r for r in rows if r[0] == seed and r[1] == 1])
            show(f"{seed} rounds 2-8", [r for r in rows if r[0] == seed and r[1] > 1])


def verify(output):
    main = HERE / "cuda-dense"
    baseline.audit(main)
    diagnostic = json.loads(output.read_text())
    assert diagnostic["diagnostic"] == metadata()
    for n in baseline.LIMITS:
        name = f"d2-pairs-{n}-a6000.json"
        original = json.loads((HERE.parent / name).read_text())
        replay = json.loads((main / name).read_text())
        results = [replay, diagnostic] if n == N else [replay]
        for run in results:
            for key in ("device", "gpu", "driver", "runtime", "cublas", "cupy", "numpy",
                        "tf32", "sources", "pair_sources", "n", "limit_gib", "relative_error_limit"):
                assert run[key] == original[key], key
            assert run["free_start"] >= (run["limit_gib"] + 3)*2**30
            for case, ref in zip(run["cases"], original["cases"], strict=True):
                paired.check_pair(case, *baseline.LABELS, ref["seed"], baseline.LIMITS[n])
                for key in ("hashes", "order", "norm", "errors", "replay"):
                    assert case[key] == ref[key], key
                if run is diagnostic:
                    assert case["additional_untimed_calls"] == list(baseline.LABELS)*EXTRA
                    assert case["total_warmups_per_method"] == 1+EXTRA
            warmups = 1+EXTRA if run is diagnostic else 1
            summarize(run, f"n={n}, {warmups} warm-up calls per method per input")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--check", type=Path, nargs="?", const=HERE / "cuda-warmup-10240.json")
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    if not __debug__ or (args.output and (not args.plan or args.output.exists())):
        parser.error("enable assertions and give --plan with a new --output")
    with patch.object(paired.sm, "TOLERANCE", baseline.TOLERANCE):
        if args.check:
            verify(args.check)
        else:
            measure(args.plan.resolve(), args.output.resolve())
