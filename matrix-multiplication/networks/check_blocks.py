"""Rebuild the paired M5 and RTX A6000 block table from individual measurements."""
import argparse
import csv
from io import StringIO
from itertools import product
import json
from math import isfinite
from statistics import median

from block_streams import input_hashes, streams
import structured_cuda as cuda
import structured_metal as sm

HERE = cuda.HERE
TABLE = HERE / "block-comparison.csv"


def audit():
    reports = [json.loads((HERE / path).read_text()) for path in
               ("structured-m5.json", "structured-m5-large.json", "structured-a6000.json")]
    small, large, nvidia = reports
    for report in reports:
        assert report["cycles"] == 2 and report["relative_error_limit"] == sm.TOLERANCE
    assert nvidia["source_sha256"] == cuda.sources()
    env = nvidia["environment"]
    assert env["device"] == "NVIDIA RTX A6000" and env["tf32"] is False
    apple_sources = {name:sha for name,sha in cuda.sources().items()
                     if name not in ("structured_cuda.py","timing.py")}
    apple_sources[sm.RUNNER.name] = sm.digest(sm.RUNNER.read_bytes())
    for report in small,large:
        assert report["source_sha256"] == apple_sources and report["gpu_status"] == "measured"
    cases = {}
    for device, report in zip(("M5","M5","A6000"),reports,strict=True):
        for case in report["cases"]:
            key = device,case["tile"],(case["outer"],case["upper"]),case["seed"]
            assert key not in cases
            cases[key] = case
    assert set(cases) == set(product(("M5","A6000"),cuda.WIDTHS,cuda.MASKS,cuda.SEEDS))
    for seed in cuda.SEEDS:
        pair = streams(seed)
        for k,mask in product(cuda.WIDTHS,cuda.MASKS):
            q,upper = mask
            hashes = {name:input_hashes(x,q,k,upper) for name,x in pair.items()}
            plans = list(cuda.circuits(q,k,upper))
            for device, direct in (("M5","dense_mps"),("A6000","dense_cublas")):
                case = cases[device,k,mask,seed]
                assert case["input_sha256"] == hashes[device] and case["order"] == q*k
                assert set(case["maps"]) == {p[0] for p in plans}
                for label,count,leaf,source in plans:
                    entry = case["maps"][label]
                    assert entry["block_products"] == count and entry["tile"] == leaf
                    if device == "A6000":
                        assert entry["cu_sha256"] == sm.digest(source.encode())
                methods = [p[0] for p in plans]+[direct]
                candidates = ("structured",) if upper is not None else ("tetrahedron","bilr")
                raw = case["gpu_raw"]
                assert raw["warmups"] == 2
                if device == "M5":
                    assert raw["device"] == "Apple M5" and not raw["mps_allow_reduced_precision"]
                    assert not raw["metal_fast_math"]
                assert set(raw["samples_ms"]) == set(raw["submit_ms"]) == set(case["gpu_error"]) == set(methods)
                assert case["paired"] == sm.paired_stats(raw,methods,candidates,sm.paired_order(seed,2,methods))
                for error in case["gpu_error"].values():
                    assert 0 <= error["relative_frobenius"] <= sm.TOLERANCE
                    assert 0 <= error["max_absolute"] and isfinite(error["max_absolute"])
    return cases


def rows(cases):
    for device,k,mask in product(("M5","A6000"),cuda.WIDTHS,cuda.MASKS):
        q,upper = mask
        group = [cases[device,k,mask,seed] for seed in cuda.SEEDS]
        direct = "dense_mps" if device == "M5" else "dense_cublas"
        for clock,field in (("gpu","samples_ms"),("wall","submit_ms")):
            times = {m:[v for c in group for v in c["gpu_raw"][field][m]]
                     for m in sorted(group[0]["gpu_error"])}
            for method,t in times.items():
                def saving(control):
                    if method not in ("structured","tetrahedron","bilr") or control not in times:
                        return ""
                    return round(100*median(1-a/b for a,b in zip(t,times[control],strict=True)),6)
                wins = sum(all(a < other[i] for m,other in times.items() if m != method)
                           for i,a in enumerate(t))
                yield dict(device=device,suite="dense" if upper is None else "structured",
                           outer=q,right="upper" if upper else "dense",tile=k,order=q*k,
                           clock=clock,method=method,median_ms=round(median(t),7),
                           max_relative_error=max(c["gpu_error"][method]["relative_frobenius"] for c in group),
                           vs_path_pct=saving("masked_classical"),vs_strassen_pct=saving("dense_strassen"),
                           vs_direct_pct=saving(direct),wins_all=wins,rounds=len(t))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions to audit measurements")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true",help="regenerate block-comparison.csv")
    args = parser.parse_args()
    results = list(rows(audit()))
    stream = StringIO()
    writer = csv.DictWriter(stream,fieldnames=list(results[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
    if args.write:
        TABLE.write_text(stream.getvalue())
    assert TABLE.read_text() == stream.getvalue(), "block-comparison.csv is stale"
    print("Verified 40 cases per device, 640 four-way rounds and 2,560 timed products.")
