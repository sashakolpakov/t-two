"""Audit intermediate dense orders, using original D2 and two-strip Strassen schedules.

From this directory in a t-two checkout with NumPy, use
    python3 -B check_cuda.py
to regenerate the plans, count operations and check the saved measurements.
For new runs, use
    python3 -B check_cuda.py --export fresh
Copy fresh/ to the NVIDIA host, set PYTHONPATH to matrix-multiplication/networks
in that checkout and follow README.md from the copy of fresh/.
Check the new results with --check fresh once all experiments have completed.
Use --plans-only to test the generated schedules without any measurements.
"""
import argparse
from contextlib import chdir
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import copyfile
from statistics import median
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import midpoint_cuda
from run_cuda import LIMIT, ORDERS

HERE = Path(__file__).resolve().parent
NETWORKS = HERE.parent
BASE = 10240
TESTED = (BASE, midpoint_cuda.N, *ORDERS)
sys.path[:0] = [str(NETWORKS), str(NETWORKS.parent)]
import cuda_scale
import d2_pairs_cuda as baseline
import live_cuda
from repro import counts


def export(folder):
    files = live_cuda.export_checkout()
    live_cuda.verify_sources(files)
    for name in live_cuda.SOURCES:
        (folder / name).write_bytes(files[f"{BASE}/{name}"])
    for path in (HERE / "run_cuda.py", HERE / "midpoint_cuda.py", Path(cuda_scale.__file__)):
        copyfile(path, folder / path.name)


def normalized(source, n, k):
    """Compare addresses in block units, retaining every sign and coefficient."""
    def offset(match):
        index, raw = match.groups()
        addr = int(raw)
        if index == "j" and not adj:
            row, col = divmod(addr, n)
            assert row < n and row % k == col % k == 0
            return f"[j+block({row//k},{col//k})]"
        units, remainder = divmod(2*addr, k*k)
        assert remainder == 0
        return f"[{index}+halfblocks({units})]"

    parts = source.replace(f"(i/{k})*{n}+i%{k}", "(i/K)*N+i%K").split('extern "C"')
    for i in range(1, len(parts)):
        adj = "void adj" in parts[i]
        parts[i] = re.sub(r"\[([ij])\+(\d+)u\]", offset, parts[i])
    return parts


def check_plan(folder, n):
    scaled = folder if n == BASE else folder / str(n)
    with chdir(folder):
        if n == midpoint_cuda.N:
            midpoint_cuda.scale(n, scaled)
        elif n != BASE:
            cuda_scale.scale(n)
            other = folder / f"independent-{n}"
            midpoint_cuda.scale(n, other)
            for name in live_cuda.SOURCES:
                assert (other/name).read_bytes() == (scaled/name).read_bytes(), name
    base = json.loads((folder / "plan.json").read_text())
    plan = json.loads((scaled / "plan.json").read_text())
    assert set(plan["methods"]) == {"d2", "hs2"}
    assert set(plan["buffers"]) == set(base["buffers"])
    for name, size in plan["buffers"].items():
        assert size*BASE**2 == base["buffers"][name]*n**2
    costs = {}
    for label, divisor in (("d2", 20), ("hs2", 8)):
        source = (scaled / f"{label}.cu").read_text()
        original = (folder / f"{label}.cu").read_text()
        assert normalized(source, n, n//divisor) == normalized(original, BASE, BASE//divisor)
        steps = plan["methods"][label]
        for src, dst in zip(base["methods"][label], steps, strict=True):
            assert src.keys() == dst.keys()
            assert src["name"] == dst["name"] and src["buffers"] == dst["buffers"]
            if "gemm" in src:
                assert src["gemm"][0] == dst["gemm"][0]
            else:
                assert dst["threads"]*BASE**2 == src["threads"]*n**2
                for x, y in zip(src.get("params", []), dst.get("params", []), strict=True):
                    assert y*BASE**2 == x*n**2
        costs[label] = counts.count(n, label, steps, source)
    d2, hs2 = (costs[m]["total_ops"] for m in ("d2", "hs2"))
    assert 6400*(hs2-d2) == n*n*(2191*n-348836)
    print(f"{n}: D2 3990 x {n//20}³, HS2 686 x {n//16} x {n//8}², "
          f"total operations {d2} vs {hs2}, {100*(1-d2/hs2):.6f}% saved")
    return {name:sha256((scaled / name).read_bytes()).hexdigest() for name in live_cuda.SOURCES}


def check_measurement(n, hashes, folder):
    raw = json.loads((folder / f"d2-pairs-{n}-a6000.json").read_text())
    if folder == HERE:
        assert raw["gpu"] == "1"
    assert raw["n"] == n and raw["tf32"] is False and raw["device"] == "NVIDIA RTX A6000"
    limit = baseline.LIMITS.get(n, LIMIT)
    assert raw["limit_gib"] == limit and raw["free_start"] >= (limit+3)*2**30
    assert raw["relative_error_limit"] == baseline.TOLERANCE
    assert raw["sources"] == hashes and raw["pair_sources"] == baseline.pins()
    assert len({c["hashes"][name] for c in raw["cases"] for name in "ab"}) == 4
    for seed, case in zip(baseline.SEEDS, raw["cases"], strict=True):
        assert set(case["hashes"]) == {"a", "b"}
        assert all(len(bytes.fromhex(h)) == 32 for h in case["hashes"].values())
        baseline.check_pair(case, *baseline.LABELS, seed, limit)
        prior = json.loads((NETWORKS.parent/"confirmation-trials"/f"confirmation-10240-{seed}.json").read_text())
        assert case["order"] == prior["order"]
        if n == BASE and folder == HERE:
            old = json.loads((NETWORKS / "d2-pairs-10240-a6000.json").read_text())
            match, = (c for c in old["cases"] if c["seed"] == seed)
            assert case["hashes"] == match["hashes"]
    baseline.report(raw["cases"], *baseline.LABELS)
    for clock in ("gpu_ms", "wall_ms"):
        for c in raw["cases"]:
            pairs = list(zip(c[clock]["d2"], c[clock]["hs2"], strict=True))
            print(c["seed"], clock, f"{median(100*(1-a/b) for a,b in pairs):+.6f}%",
                  f"{sum(a<b for a,b in pairs)}/8 wins")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export", type=Path)
    mode.add_argument("--plans-only", action="store_true")
    mode.add_argument("--check", type=Path, default=HERE, metavar="DIR")
    parser.add_argument("--orders", type=int, nargs="+", choices=TESTED, default=TESTED)
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    if args.export:
        args.export.mkdir()
        export(args.export)
    else:
        with patch.object(baseline.sm, "TOLERANCE", baseline.TOLERANCE), TemporaryDirectory() as tmp:
            folder = Path(tmp)
            export(folder)
            for n in args.orders:
                hashes = check_plan(folder, n)
                if not args.plans_only:
                    check_measurement(n, hashes, args.check.resolve())
