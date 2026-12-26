"""Dedicated fused D2 vs two-strip Strassen measurement with the frozen order-20,480 plans."""
import argparse
from contextlib import chdir
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from dense_pairs_cuda import HERE, check_pair, report, sources, time_pair


N = 20480
SEEDS = (20261222, 20261223)
CONTROL = "hs2"
CANDIDATE = "fused"


def run(folder, output):
    with chdir(folder):
        import large
        import timing

        def measure(methods, a, b, out, seed, kind, rounds, meta, destination):
            # Keep precisely these two closures from large.run, including its original
            # allocation, map code, launch geometry and cuBLAS calls.
            assert len(a) == N and rounds == 8 and kind == "normal"
            selected = {m: methods[m] for m in (CONTROL, CANDIDATE)}
            inputs = timing.generate(a, b, seed, kind)
            record = time_pair(selected, a, b, out, seed)
            record.update(meta, hashes=inputs, n=N, kind=kind,
                          pair_sources=sources() | {"fused_pairs_cuda.py": timing.digest(__file__)})
            cases.append(record)
            report([record], CONTROL, CANDIDATE)

        cases = []
        with patch.object(large, "measure", measure):
            for seed in SEEDS:
                args = SimpleNamespace(seed=seed, kind="normal", rounds=8, output=output)
                large.run(args)
                timing.cp.get_default_memory_pool().free_all_blocks()
        with output.open("x") as f:
            json.dump(dict(cases=cases), f, indent=2, allow_nan=False)
            f.write("\n")


def audit(data):
    from hashlib import sha256
    from live_cuda import export_checkout, verify_sources
    files = export_checkout()
    pinned = verify_sources(files)[N]
    digest = lambda name: sha256((HERE / name).read_bytes()).hexdigest()
    fixed = pinned | {name: digest(name) for name in ("large.py", "mean.cu", "fused.cu")}
    cases = data["cases"]
    for case, seed in zip(cases, SEEDS, strict=True):
        assert (case["n"], case["kind"], case["device"]) == (N, "normal", "NVIDIA RTX A6000")
        assert case["tf32"] is False and case["limit_gib"] == 24 and case["free_start"] >= 27*2**30
        assert case["sources"] == fixed
        assert case["pair_sources"] == sources() | {"fused_pairs_cuda.py": digest("fused_pairs_cuda.py")}
        baseline = json.loads(files[f"cuda-scaling/n{N}-{seed}.json"])
        assert case["hashes"] == baseline["inputs"]
        original = HERE.parent / "confirmation-trials" / f"confirmation-10240-{seed}.json"
        original_order = json.loads(original.read_text())["order"]
        assert case["order"] == [[CANDIDATE if m == "d2" else m for m in row] for row in original_order]
        check_pair(case, CONTROL, CANDIDATE, seed, 24)
    report(cases, CONTROL, CANDIDATE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--check", type=Path, nargs="?", const=HERE / "fused-pairs-a6000.json")
    parser.add_argument("--plan", type=Path, help="order 20480 export containing the four original files")
    args = parser.parse_args()
    if not __debug__ or (args.output and (args.output.exists() or not args.plan)):
        parser.error("enable assertions, give --plan and choose a new output path")
    if args.check:
        audit(json.loads(args.check.read_text()))
    else:
        run(args.plan.resolve(), args.output.resolve())
