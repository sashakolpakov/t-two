"""Repeat the article's running example on three new pairs after the width sweep."""
import argparse
import json
from pathlib import Path
from statistics import median

import structured_cuda as cuda
import structured_metal as metal

SEEDS = (29601,29602,29603)
HERE = Path(__file__).resolve().parent


def run(device):
    if device == "M5":
        spec = argparse.Namespace(suite="structured",outer=[3],tiles=[1024],seeds=SEEDS,
                                  cycles=2,cpu_only=False)
        # The standard driver iterates both masks. Select only the upper case.
        from unittest.mock import patch
        from itertools import product
        def shapes(*args):
            if args == ([3],[1024],(False,True),SEEDS):
                return product([3],[1024],[True],SEEDS)
            return product(*args)
        with patch.object(metal,"product",shapes):
            report = metal.benchmark(spec)
        if report["gpu_status"] != "measured":
            raise RuntimeError(report["gpu_status"])
    else:
        import cupy as cp
        import timing
        report = dict(environment=timing.guard(4),source_sha256=cuda.sources(),cases=[])
        for seed in SEEDS:
            report["cases"].append(cuda.measure(cp,timing,3,1024,True,seed))
            cp.get_default_memory_pool().free_all_blocks()
    report["confirmation_sha256"] = metal.digest(Path(__file__).read_bytes())
    return report


def check(device,report):
    assert report["confirmation_sha256"] == metal.digest(Path(__file__).read_bytes())
    direct = "dense_mps" if device == "M5" else "dense_cublas"
    labels = ["structured","masked_classical","dense_strassen",direct]
    if device == "M5":
        assert report["gpu_status"] == "measured"
        assert report["source_sha256"] == json.loads((HERE/"structured-m5.json").read_text())["source_sha256"]
    else:
        assert report["source_sha256"] == cuda.sources() and not report["environment"]["tf32"]
        assert report["environment"]["device"] == "NVIDIA RTX A6000"
    cases = report["cases"]
    for seed,case in zip(SEEDS,cases,strict=True):
        assert (case["seed"],case["outer"],case["upper"],case["tile"]) == (seed,3,True,1024)
        assert [case["maps"][name]["block_products"] for name in labels[:-1]] == [13,14,7]
        if device == "M5":
            assert case["gpu_raw"]["device"] == "Apple M5"
        order = metal.paired_order(seed,2,labels)
        assert case["paired"] == metal.paired_stats(case["gpu_raw"],labels,["structured"],order)
        assert all(0 <= case["gpu_error"][name]["relative_frobenius"] <= metal.TOLERANCE for name in labels)
    for clock in ("samples_ms","submit_ms"):
        times = {name:[t for c in cases for t in c["gpu_raw"][clock][name]] for name in labels}
        print(device,clock,"median ms", {name:round(median(v),5) for name,v in times.items()})
        for control in labels[1:]:
            diffs = [100*(1-x/y) for x,y in zip(times["structured"],times[control],strict=True)]
            print(control, f"{median(diffs):+.2f}% {sum(x>0 for x in diffs)}/{len(diffs)}",
                  "by seed", [round(median(diffs[i:i+8]),2) for i in range(0,len(diffs),8)])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=["M5","A6000"])
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    if not args.device and not args.output:
        for device in ("M5","A6000"):
            check(device,json.loads((HERE/f"thirteen-{device.lower()}.json").read_text()))
    elif not args.device or not args.output or args.output.exists():
        parser.error("supply both --device and a new --output path, or neither for an offline audit")
    else:
        report = run(args.device)
        check(args.device,report)
        with args.output.open("x") as f:
            json.dump(report,f,indent=2,allow_nan=False)
            f.write("\n")
