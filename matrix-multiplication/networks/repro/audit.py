"""Recompute original and repeated timing tables from the packaged records.

Run python3 -B -S audit.py [--output DIR] in the extracted package.
Both clocks report paired medians. The checks compare recorded input and
program hashes, orders and numerical errors. They do not run GPU kernels.
"""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
NETWORKS = ROOT / "networks"
REPEAT = NETWORKS / "repeat-hs2"
sys.path[:0] = [str(NETWORKS), str(REPEAT)]
import cuda_crossover
import metal
import pair_report
import stages_cuda

CLOCKS = ("gpu", "wall")
CUDA_FIELDS = ("device", "gpu", "n", "driver", "runtime", "cublas", "cupy", "numpy",
               "tf32", "limit_gib", "sources")
METAL_FIELDS = ("device", "inputs", "sources", "plan_sha256", "driver_sha256", "shaders",
                "stats", "warmups", "warmup_order", "buffer_bytes", "warmup_hashes",
                "limit", "metal_fast_math", "mps_allow_reduced_precision", "errors")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def same(old, new, keys, context):
    for key in keys:
        check(old[key] == new[key], f"{context}: different {key}")


def sources(n):
    folder = ROOT / "plans" / str(n)
    return {name: digest(folder / name) for name in ("plan.json", "cuda_trials.py", "d2.cu", "hs2.cu")}


def orders(seed, candidate):
    rng = Random(seed)
    result = []
    for _ in range(4):
        names = ["hs2", candidate]
        rng.shuffle(names)
        block = [names, names[::-1]]
        rng.shuffle(block)
        result.extend(block)
    return result


def compare_cases(device, n, mask, original, repeat, *, extended=False, packaged=False, seeds=None):
    """Require identical workloads with distinct measurements for every seed."""
    apple = device == "M5"
    candidate = "structured" if mask else "d2"
    methods = {candidate, "hs2"}
    clocks = ("samples_ms", "submit_ms") if apple else ("gpu_ms", "wall_ms")
    if seeds is None:
        seeds = (*pair_report.SEEDS, 20261224) if apple and not mask else pair_report.SEEDS
    for seed, old, new in zip(seeds, original, repeat, strict=True):
        context = f"{device} {n} {mask or 'dense'} {seed}"
        same(old, new, ("seed", "order", "errors"), context)
        check(new["seed"] == seed and new["order"] == orders(seed, candidate), context)
        for field in clocks:
            check(set(old[field]) == set(new[field]) == methods and old[field] != new[field],
                  f"{context}: missing methods or identical {field}")
            check(all(len(times) == 8 and all(isfinite(t) and t > 0 for t in times)
                      for times in new[field].values()), f"{context}: invalid {field}")
        check(set(new["errors"]) == methods, context)
        if apple:
            fields = METAL_FIELDS
            if packaged:
                # The first dense package omitted compile-time statistics.
                # Compare all package runs directly with the frozen Metal assets.
                fields = tuple(f for f in fields if f not in ("sources", "stats"))
                key = metal.case_key(seed, mask)
                manifest = read(ROOT / "metal_assets/manifest.json")
                reference, pins = manifest["reference"][key], manifest["sha256"]
                check(new["archive_inputs_match"] and new["archive_outputs_match"]
                      and new["archive_receipt_sha256"] == reference["receipt_sha256"]
                      and new["inputs"] == reference["inputs"]
                      and new["warmup_hashes"] == reference["outputs"]
                      and new["driver_sha256"] == pins["native.mm"]
                      and new["plan_sha256"] == pins[f"plan-{key}.json"]
                      and new["shaders"] == {k: pins[v] for k, v in reference["shaders"].items()},
                      f"{context}: Metal archive mismatch")
                if mask or len(seeds) == 1:
                    check(new["stats"] == reference["stats"]
                          and new["runner_sha256"] == digest(ROOT / "metal.py"),
                          f"{context}: Metal runner or statistics mismatch")
            same(old, new, fields, context)
            check(new["device"] == "Apple M5" and new["n"] == n
                  and new["cohort"] == (mask or "confirmation") and new["warmups"] == 1
                  and not new["metal_fast_math"] and not new["mps_allow_reduced_precision"]
                  and old["measured_end_unix"] < new["measured_start_unix"] < new["measured_end_unix"],
                  context)
            for name, error in new["errors"].items():
                check(error["passed"] and error["entries"] == n*n
                      and error["sha256"] == new["warmup_hashes"][name], context)
        else:
            same(old, new, ("hashes", "norm", "replay"), context)
            check(new["errors"] == new["replay"] and 0 < new["norm"] < float("inf"), context)
            if mask:
                same(old, new, (*CUDA_FIELDS, "mask", "control", "runner", "original", "plan_bytes"), context)
                size = sum(read(ROOT / "plans" / str(n) / "plan.json")["buffers"].values())
                check(new["mask"] == mask and new["control"] == "hs2" and new["n"] == n
                      and new["gpu"] == "1" and new["device"] == "NVIDIA RTX A6000"
                      and new["tf32"] is False and new["original"] == sources(n)
                      and new["plan_bytes"] == size, context)
            else:
                check(old["warmups"] == new["warmups"] == 1, context)
                if extended:
                    check(new["additional_untimed_calls"] == ["hs2", "d2"] * 5
                          and new["total_warmups_per_method"] == 6, context)


def saved(pairs):
    return round(100 * median(1 - x/y for x, y in pairs), 6)


def paired_rows(originals, repeats, inputs, dense_inputs):
    for device, n in pair_report.PLATFORMS:
        for mask, product in [(None, "GG"), *pair_report.MASKS.items()]:
            candidate = "structured" if mask else "d2"
            if device == "M5":
                before, after = (("hexagon-masks", "m5-masks") if mask else
                                 ("hexagon-replay", "m5-dense"))
                names = ([f"m5-{n}-{mask}-{s}.json" for s in pair_report.SEEDS] if mask else
                         [f"confirmation-{n}-{s}.json" for s in (*pair_report.SEEDS, 20261224)])
            elif mask:
                before, after = "masked-pairs-cuda", "cuda-masks"
                names = [f"{n}-{mask}-{s}-hs2.json" for s in pair_report.SEEDS]
            else:
                old, new = dense_inputs[n]
            if device == "M5" or mask:
                old = [read(NETWORKS / before / name) for name in names]
                new = [read(REPEAT / after / name) for name in names]
            compare_cases(device, n, mask, old, new)
            args = device, n, product, candidate, "hs2"
            prior, first = pair_report.summarize(*args, old)
            row, second = pair_report.summarize(*args, new)
            originals.append(prior)
            for previous, current in zip(first, second, strict=True):
                seed_row = dict(device=device, order=n, product=product, candidate=candidate,
                                control="hs2", seed=current["seed"], rounds=8)
                for clock in CLOCKS:
                    x, y = current[clock]
                    seed_row[clock + "_candidate_ms"] = round(median(x), 6)
                    seed_row[clock + "_control_ms"] = round(median(y), 6)
                    seed_row[clock + "_saved_pct"] = saved(zip(x, y, strict=True))
                    seed_row[clock + "_wins"] = sum(a < b for a, b in zip(x, y, strict=True))
                    seed_row[clock + "_previous_pct"] = saved(zip(*previous[clock], strict=True))
                inputs.append(seed_row)
            for clock in CLOCKS:
                key = clock + "_saved_pct"
                row["previous_" + key] = prior[key]
                row[clock + "_change_pp"] = round(row[key] - prior[key], 6)
                times = [pair for case in second for pair in zip(*case[clock], strict=True)]
                row[clock + "_saved_ms"] = round(median(y-x for x, y in times), 6)
                row[clock + "_rounds_3_to_8_pct"] = saved(
                    pair for i, pair in enumerate(times) if i % 8 >= 2)
            repeats.append(row)


def cuda_dense(n, sweep_inputs):
    name = f"d2-pairs-{n}-a6000.json"
    old = read(NETWORKS / name)
    new = read(REPEAT / "cuda-dense" / name)
    same(old, new, (*CUDA_FIELDS, "pair_sources", "relative_error_limit"), name)
    check(new["sources"] == sources(n) and new["gpu"] == "0" and new["n"] == n
          and new["device"] == "NVIDIA RTX A6000" and new["tf32"] is False
          and new["relative_error_limit"] == 2e-4, name)
    for case in new["cases"]:
        check(case["hashes"] == sweep_inputs[n, case["seed"]], f"{name}: input mismatch")
    return old["cases"], new["cases"]


def package_rows():
    """Separate runs of the single-file dense experiment on both devices."""
    runs = NETWORKS / "repro/runs"
    for device, n in pair_report.PLATFORMS:
        if device == "M5":
            names = [f"confirmation-{n}-{seed}.json" for seed in (*pair_report.SEEDS, 20261224)]
            old = [read(REPEAT / "m5-dense" / name) for name in names]
            new = [read(runs / "m5" / name) for name in names]
        else:
            name = f"d2-pairs-{n}-a6000.json"
            prior = read(REPEAT / "cuda-dense" / name)
            result = read(runs / "a6000" / name)
            same(prior, result, (*CUDA_FIELDS, "pair_sources", "relative_error_limit"), name)
            old, new = prior["cases"], result["cases"]
        compare_cases(device, n, None, old, new, packaged=True)
        yield pair_report.summarize(device, n, "GG", "d2", "hs2", new)[0]


def latest_rows(repeat, package):
    """Use the most recent complete session per case, retaining paired_rows order."""
    masks, summaries = {}, []
    for mask, product in pair_report.MASKS.items():
        names = [f"m5-10240-{mask}-{s}.json" for s in pair_report.SEEDS]
        old = [read(REPEAT / "m5-masks" / name) for name in names]
        new = [read(NETWORKS / "repro/runs/m5-masks" / name) for name in names]
        compare_cases("M5", 10240, mask, old, new, packaged=True)
        summaries.extend(metal.summarize([case]) for case in new)
        summaries.append(metal.summarize(new))
        masks[product] = pair_report.summarize("M5", 10240, product, "structured", "hs2", new)[0]
    mask_source = "repro/runs/m5-masks/summary.csv"
    check(render(summaries).encode() == (NETWORKS / mask_source).read_bytes(),
          "Metal mask summaries differ from the package records")

    dense = {(r["device"], r["order"]): r for r in package}
    for row in repeat:
        if row["product"] == "GG":
            current = dense[row["device"], row["order"]]
            source = "repro/runs/package.csv"
        elif row["device"] == "M5":
            current, source = masks[row["product"]], mask_source
        else:
            # The CUDA mask package check only ran one of the two seeds.
            current, source = row, "repeat-hs2/summary.csv"
        same(row, current, ("device", "order", "product", "candidate", "control", "rounds",
                            "candidate_error", "control_error"), source)
        yield {k: current[k] for k in package[0]} | {"source": source}


def single_seed_tables():
    """Two successive runs on the first dense input, kept out of the full sessions."""
    runs = NETWORKS / "repro/runs"
    seed = pair_report.SEEDS[0]
    name = f"confirmation-10240-{seed}.json"
    prior = read(runs / "m5" / name)
    for label in ("metal-check", "metal-final"):
        record = read(runs / label / name)
        compare_cases("M5", 10240, None, [prior], [record], packaged=True, seeds=(seed,))
        summary = render([metal.summarize([record])])
        check(summary.encode() == (runs / label / "summary.csv").read_bytes(),
              f"{label} summary differs from the raw record")
        yield label + ".csv", summary
        prior = record


def warmup_rows(original, repeat):
    extra = read(REPEAT / "cuda-warmup-10240.json")
    check(extra["diagnostic"] == dict(
        script_sha256=digest(REPEAT / "warmup_cuda.py"), extra_warmups_per_method=5,
        synchronize_after_each=True, placement="after checked warm-ups, before paired rounds"),
        "extended warm-up metadata")
    same(read(NETWORKS / "d2-pairs-10240-a6000.json"), extra,
         (*CUDA_FIELDS, "pair_sources", "relative_error_limit"), "extended warm-up")
    compare_cases("A6000", 10240, None, original, extra["cases"], extended=True)
    filters = {
        "all": lambda i, first: True,
        "first": lambda i, first: i == 0,
        "rounds_2_to_8": lambda i, first: i > 0,
        "rounds_3_to_8": lambda i, first: i > 1,
        "D2_first": lambda i, first: first,
        "HS2_first": lambda i, first: not first,
    }
    for label, cases in (("original", original), ("repeat", repeat), ("extended", extra["cases"])):
        _, details = pair_report.summarize("A6000", 10240, "GG", "d2", "hs2", cases)
        for clock in CLOCKS:
            for subset, include in filters.items():
                times = [(x, y) for case in details
                         for i, (x, y) in enumerate(zip(*case[clock], strict=True))
                         if include(i, case["first"][i])]
                x, y = zip(*times)
                yield dict(session=label, warmups=6 if label == "extended" else 1,
                           clock=clock, subset=subset, rounds=len(times),
                           d2_ms=round(median(x), 6), hs2_ms=round(median(y), 6),
                           saved_pct=saved(times), wins=sum(a < b for a, b in times))


def stage_rows():
    for n in stages_cuda.ORDERS:
        plan = read(ROOT / "plans" / str(n) / "plan.json")
        # The profiler sums events within each round before computing medians.
        for method, values in stages_cuda.audit(n, plan, REPEAT).items():
            yield dict(order=n, method=method, **values)


def sweep_rows():
    """Pool by card within each session and order, never across sessions."""
    records = cuda_crossover.records()
    hashes, groups = {}, defaultdict(list)
    for record in records:
        n, seed = record["n"], record["seed"]
        check(record["sources"] == sources(n), f"{record['source']}: plan or source mismatch")
        check(hashes.setdefault((n, seed), record["inputs"]) == record["inputs"],
              f"{n} seed {seed}: inconsistent CUDA input hashes")
        groups[record["sample"], record["card"], n].append(record)
    rows = []
    for (sample, card, n), group in groups.items():
        for clock, field in zip(CLOCKS, ("samples_ms", "wall_ms"), strict=True):
            times = {m: [t for r in group for t in r[field][m]] for m in cuda_crossover.METHODS}
            summary = {"median_ms": {m: median(v) for m, v in times.items()}}
            row = dict(session=sample, card=card, order=n, clock=clock, inputs=len(group),
                       rounds=len(times["d2"]))
            for method, value in summary["median_ms"].items():
                row[method + "_ms"] = round(value, 6)
            for control in ("hs2", "cublas"):
                values = [100 * (1 - d/t) for d, t in zip(times["d2"], times[control], strict=True)]
                wins = sum(v > 0 for v in values)
                row["vs_" + control + "_pct"] = round(median(values), 6)
                row["vs_" + control + "_wins"] = wins
                summary["d2_vs_" + control] = dict(
                    rounds=len(values), wins=wins, median_paired_saving_pct=median(values))
            if sample == "Replay":
                check(len(group) == 1 and read(ROOT / group[0]["source"])["summary"][clock] == summary,
                      f"{n}: replay {clock} summary")
            rows.append(row)
    check(len(rows) == 20 and sum(r["rounds"] for r in rows if r["clock"] == "gpu") == 84,
          "unexpected three-way sweep coverage")
    return rows, hashes


def render(rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def tables():
    sweep, hashes = sweep_rows()
    dense = {n: cuda_dense(n, hashes) for n in stages_cuda.ORDERS}
    original, repeat, inputs = [], [], []
    paired_rows(original, repeat, inputs, dense)
    check(len(repeat) == len(original) == 12 and len(inputs) == 25
          and sum(r["rounds"] for r in repeat) == 200, "unexpected paired trial coverage")
    with (NETWORKS / "paired-products.csv").open(encoding="utf-8", newline="") as f:
        published = [r for r in csv.DictReader(f)
                     if r["control"] == "hs2" and r["candidate"] in ("d2", "structured")]
    check(render(original) == render(published), "original HS2 comparison differs from paired-products.csv")
    package = list(package_rows())
    files = {"original.csv": render(original), "sweep.csv": render(sweep),
             "package.csv": render(package)}
    for name, rows in (("summary", repeat), ("inputs", inputs), ("warmups", list(warmup_rows(*dense[10240]))),
                       ("stages", list(stage_rows()))):
        filename = name + ".csv"
        files[filename] = render(rows)
        check((REPEAT / filename).read_text(encoding="utf-8") == files[filename],
              f"recomputed {filename} differs from the archive")
    files["latest-hs2.csv"] = render(list(latest_rows(repeat, package)))
    for name in ("package.csv", "latest-hs2.csv"):
        check((NETWORKS / "repro/runs" / name).read_bytes() == files[name].encode(),
              f"recomputed {name} differs from the archive")
    files.update(single_seed_tables())
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, metavar="DIR",
                        help="save ten CSVs in a new or existing directory, preserving unrelated files")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O to enable the archived checks")
    try:
        files = tables()
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            for name, text in files.items():
                path = args.output / name
                if path.exists():
                    check(path.read_bytes() == text.encode("utf-8"), f"refusing to replace {path}")
            for name, text in files.items():
                path = args.output / name
                if not path.exists():
                    with path.open("x", encoding="utf-8", newline="") as f:
                        f.write(text)
    except (AssertionError, OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.error(f"evidence check failed: {exc or 'invalid record'}")
    print("Verified 12 original and 12 repeated HS2 comparisons, 200 paired rounds per session.")
    print("Verified 56 additional paired rounds from the local and SSH package runs.")
    print("Verified the 12 latest complete HS2 comparisons, including 48 Metal mask rounds, "
          "and two separate eight-round Metal checks.")
    print("Verified the six-warm-up test, Gaussian stage profiles at 10,240 and 20,480, "
          "and 84 three-way CUDA rounds.")
    if args.output:
        print(f"CSV tables in {args.output}")


if __name__ == "__main__":
    main()
