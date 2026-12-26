"""Replay larger structured Metal cases, or audit all stored M5 comparisons."""
from argparse import ArgumentParser, Namespace
from collections import defaultdict
from itertools import chain, product
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory

import structured_metal as sm

HERE = Path(__file__).resolve().parent
OUTER = (3, 4)
SEEDS = (29511, 29513)
SMALL = (64, 128)
LARGE = (512, 1024)


def run_large(path):
    if path is None or path.exists():
        raise ValueError("choose a fresh --output file")
    args = Namespace(suite="all", outer=OUTER, tiles=LARGE, seeds=SEEDS,
                     cycles=2, cpu_only=False)
    result = sm.benchmark(args)
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(result["gpu_status"], "| fully CPU-validated", len(result["cases"]), "cases")
    if result["gpu_status"] != "measured":
        raise RuntimeError("Metal device unavailable")


def verify_structured(file, tiles=None):
    report = json.loads((HERE / file).read_bytes())
    assert report["gpu_status"] == "measured" and report["cycles"] == 2
    assert report["relative_error_limit"] == sm.TOLERANCE
    sources = [HERE / "structured_metal.py", HERE / "structured_cubes.py",
               HERE / "order_three_cubature.py", HERE.parent / "check.py", sm.RUNNER]
    pins = {p.name: sm.digest(p.read_bytes()) for p in sources}
    if file == "band-m5.json":
        import band_metal as band
        pins["band_metal.py"] = sm.digest(Path(band.__file__).read_bytes())
        shapes = product(band.OUTER, (band.TILE,), (False,), band.SEEDS)
    elif file == "triangle-m5.json":
        import triangle_metal as triangle
        pins = triangle.sources()
        shapes = product((3,), (triangle.TILE,), (True,), triangle.SEEDS)
    elif file == "thirteen-m5.json":
        assert report["confirmation_sha256"] == sm.digest((HERE/"confirm_thirteen.py").read_bytes())
        shapes = product((3,), (1024,), (True,), (29601,29602,29603))
    else:
        shapes = chain(product(OUTER, tiles, (False, True), SEEDS),
                       product((3,), tiles, (None,), SEEDS))
    assert report["source_sha256"] == pins
    groups = defaultdict(list)
    with TemporaryDirectory() as temp:
        work = Path(temp)
        for case, (q, k, upper, seed) in zip(report["cases"], shapes, strict=True):
            # Rebuild the exact gates, inputs, MSL source and plan. The independent
            # CPU errors can differ with the BLAS library, so compare bounds only.
            candidates = ("structured",)
            if file == "band-m5.json":
                info, reference, plan = band.make_case(work, q, k, seed)
                mask = "band_right"
            elif file == "triangle-m5.json":
                info, reference, plan = triangle.make_case(work, k, seed)
                candidates = ("triangle",)
                mask = "equilateral"
            else:
                info, reference, _ = sm.make_case(work, q, k, upper, seed, 2)
                plan = json.loads((work / "plan.json").read_bytes())
                mask = {None:"unmasked", False:"dense_right", True:"upper_right"}[upper]
                if file == "thirteen-m5.json":
                    mask = "upper_confirmation"
                if upper is None:
                    candidates = ("tetrahedron", "bilr")
            del reference
            for key, expected in info.items():
                if key != "cpu_replay":
                    assert case[key] == expected, (file, key, q, k, upper, seed)
            raw = case["gpu_raw"]
            assert raw["device"] == "Apple M5" and raw["warmups"] == 2
            assert not raw["metal_fast_math"] and not raw["mps_allow_reduced_precision"]
            assert raw["methods"] == plan["methods"] and raw["warmup_order"] == sorted(plan["methods"])
            assert raw["buffer_bytes"] == dict(plan["buffers"], a=4*(q*k)**2, b=4*(q*k)**2)
            methods = list(info["cpu_replay"])
            for runs in (case["gpu_error"], case["cpu_replay"]):
                assert set(runs) == set(methods)
                for error in runs.values():
                    assert 0 <= error["relative_frobenius"] <= sm.TOLERANCE
                    assert 0 <= error["max_absolute"] and isfinite(error["max_absolute"])
            assert case["paired"] == sm.paired_stats(raw, methods, candidates, plan["order"])
            groups[(q*k, k, mask), candidates].append((raw, case["gpu_error"]))
    for (key, candidates), group in groups.items():
        yield from summarize(key, group, candidates)


def verify_live():
    import live_metal as live
    from check_strip_trials import hardware
    data = json.loads((HERE / "live-m5.json").read_bytes())
    assert data["status"] == "measured" and data["n"] == live.N
    assert tuple(data["methods"]) == live.LABELS
    group = []
    sources = live.frozen.pins() | {"networks/live_metal.py": sm.digest(Path(live.__file__).read_bytes())}
    for record, audit, seed in zip(data["measurements"], data["plans"], live.frozen.SEEDS, strict=True):
        (plan, _, stats, _), expected = live.pinned_plan(seed)
        assert audit == expected and record["seed"] == seed and record["n"] == live.N
        assert record["sources"] == sources and record["stats"] == stats
        assert record["inputs"] == audit["input_sha256"]
        live.check_inputs(seed, record["inputs"])
        hardware(record, dict(plan["buffers"], a=4*live.N**2, b=4*live.N**2), live.N)
        assert record["plan_sha256"] == audit["plan_sha256"]
        assert record["shaders"] == audit["shader_sha256"]
        assert record["order"] == audit["order"] and record["warmups"] == 1
        assert record["warmup_order"] == sorted(live.LABELS)
        assert record["limit"] == 2e-4 and record["paired"] == live.paired([record])
        prior = live.frozen.ROOT / f"confirmation-{live.N}-{seed}.json"
        prior_hashes = json.loads(prior.read_bytes())["warmup_hashes"]
        for method in live.LABELS:
            error = record["errors"][method]
            assert error["passed"] and error["entries"] == live.N**2
            assert 0 <= error["relative_frobenius"] < record["limit"]
            assert record["warmup_hashes"][method] == error["sha256"]
            if method in prior_hashes:
                assert prior_hashes[method] == error["sha256"]
        group.append((record, record["errors"]))
    assert data["paired_all_rounds"] == live.paired(data["measurements"])
    yield from summarize((live.N, 512, "order20"), group, ("d2",))
    yield from summarize((live.N, 640, "order20"), group, ("hs2",), only="mps")


def summarize(key, group, candidates, only=None):
    n, k, mask = key
    for candidate in candidates:
        for control in ([only] if only else sorted(group[0][1].keys() - {candidate})):
            row = dict(n=n, candidate_leaf_rows=k, workload=mask, inputs=len(group),
                       candidate=candidate, control=control)
            for clock, field in (("gpu", "samples_ms"), ("wall", "submit_ms")):
                pairs = [pair for raw, _ in group for pair in
                         zip(raw[field][candidate], raw[field][control], strict=True)]
                row["rounds"] = len(pairs)
                row[clock+"_candidate_ms"] = round(median(a for a,b in pairs), 6)
                row[clock+"_control_ms"] = round(median(b for a,b in pairs), 6)
                row[clock+"_saved_ms"] = round(median(b-a for a,b in pairs), 6)
                row[clock+"_saved_pct"] = round(100*median(1-a/b for a,b in pairs), 6)
                row[clock+"_wins"] = sum(a < b for a,b in pairs)
            for name, label in ((candidate, "candidate"), (control, "control")):
                row[label+"_max_relative_error"] = max(e[name]["relative_frobenius"] for _,e in group)
            yield row


def check():
    rows = [*verify_structured("structured-m5.json", SMALL),
            *verify_structured("structured-m5-large.json", LARGE),
            *verify_structured("thirteen-m5.json"), *verify_structured("band-m5.json"),
            *verify_structured("triangle-m5.json"), *verify_live()]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--large", action="store_true", help="time leaf widths 512 and 1024 on Metal")
    mode.add_argument("--check", action="store_true", help="audit stored M5 records without Metal")
    parser.add_argument("--output", type=Path, help="new JSON file for --large")
    args = parser.parse_args()
    if not __debug__:
        parser.error("keep assertions enabled")
    if args.large:
        run_large(args.output)
    elif args.output:
        parser.error("--output is only for --large")
    else:
        check()


if __name__ == "__main__":
    main()
