"""Audit eight-method FP32 trials on CPU and print the paired CSV.

Default to complete orders. Pass individual report paths or --partial for
an interim audit. Only warmup hashes and recorded errors survive the trial.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from datetime import datetime
from hashlib import sha256
from io import StringIO
from itertools import combinations
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

import basis_trials as bt
import check_cycle_trials as prior
import cycle_trials as ct


ROOT = Path(__file__).resolve().parent / "basis-trials"
LABELS = ("rs", "rs2", "rsb", "rg2", "cyclic", "c2", "cf", "cb")
OFFSETS = (176821, 516739, 883211)
PAIRS = [(b, a) for a, b in combinations(LABELS, 2)]


def expected_files(wide):
    assert tuple(bt.LABELS) == LABELS and tuple(bt.OFFSETS) == OFFSETS
    assert tuple(bt.ORDERS) in ((1024, 8192), (1024, 8192, 10240))
    orders = sorted(set(bt.ORDERS) | ({10240} if wide else set()))
    return {f"basis-{n}-{n+offset}.json": (n, n+offset)
            for n in orders for offset in (OFFSETS[:1] if n == 1024 else OFFSETS)}


def machine(d):
    return tuple(d[key] for key in ("device", "os", "numpy", "max_threadgroup_memory_bytes",
                                     "recommended_max_working_set_bytes"))


def hardware(d, plan, n):
    assert d["device"] == "Apple M5" and d["os"] and d["numpy"]
    assert d["threads_per_threadgroup"] == 256 and d["max_threadgroup_memory_bytes"] == 32768
    assert d["metal_fast_math"] is False and d["mps_allow_reduced_precision"] is False
    assert d["pair_positions"] == [(i&17) | ((i&6)<<1) | ((i&8)>>2) for i in range(32)]
    assert d["build"] == ct.rd.vg.BUILD[:-1] + ["native.mm"]
    assert d["driver_sha256"] == prior.digest(ct.cn.driver_source(False))
    assert d["timing"] == "GPU command buffer end minus start time, milliseconds"
    assert d["submit_timing"] == (
        "Monotonic wall milliseconds from command buffer creation through completion")
    sizes = d["buffer_bytes"]
    assert sizes == {k: 4*n*n if type(v) is str else v for k, v in plan["buffers"].items()}
    assert all(type(b) is int and b > 0 and b%4 == 0 for b in sizes.values())
    assert sizes["a"] == sizes["b"] == sizes["out"] == 4*n*n
    k = n//(20 if n == 10240 else 16)
    total = sum(sizes.values())
    assert total == (2602 if n == 10240 else 2037)*4*k*k
    assert total <= min(d["recommended_max_working_set_bytes"], 3000*2**20)
    assert (50 if total > 2**31 else 25) <= d["free_pct_before"] <= 100
    start, end = (datetime.fromisoformat(d[x]).timestamp() for x in ("start", "end"))
    assert start < end
    samples = d["vm_samples"]
    assert samples[0][1] == 1 and samples[0][0] <= start < end <= samples[-1][0]
    assert all(a[0] < b[0] for a, b in zip(samples, samples[1:]))
    assert all(math.isfinite(t) and level in (1, 2, 4) for t, level in samples)
    assert any(start <= t <= end for t, _ in samples)


def paired_order(d, plan, seed):
    assert d["profile"] is None and d["labels"] == list(LABELS)
    assert d["warmup_order"] == sorted(LABELS) and d["warmups"] == plan["warmups"] == 1
    order = d["order"]
    assert order == plan["order"] == ct.rd.orders(LABELS, seed, 1)
    assert len(order) == len(LABELS)
    for row in [*order, *zip(*order, strict=True)]:
        assert Counter(row) == Counter(LABELS)
    adjacent = Counter((i, j) for row in order for i, j in zip(row, row[1:]))
    assert all(adjacent[i,j] == int(i != j) for i in LABELS for j in LABELS)
    for clock in ("samples_ms", "submit_ms"):
        assert set(d[clock]) == set(LABELS)
        for xs in d[clock].values():
            assert len(xs) == len(order)
            assert all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in xs)


def outcomes(d, n):
    errors = d["errors"]
    assert set(errors) == set(LABELS) and d["limit"] == 0.0002
    for label, e in errors.items():
        assert e["entries"] == n*n and e["passed"] is True
        assert re.fullmatch("[0-9a-f]{64}", e["sha256"])
        assert 0 <= e["relative_frobenius"] < d["limit"]
        assert math.isfinite(e["max_abs"]) and e["max_abs"] >= 0
        assert (e["relative_frobenius"] == 0) == (e["max_abs"] == 0)
        if n == 1024 and label in LABELS[:4]:
            assert e["max_abs"] == 0, label
    for first, second in (("rs", "rs2"), ("cyclic", "c2")):
        assert errors[first] == errors[second], (first, second)


def arithmetic(n, label, stat, steps, buffers):
    """Independent scalar counts, including the first add to zero on every dot."""
    control = label in LABELS[:4]
    order = 8 if control else (20 if n == 10240 else 16)
    k = n//order
    h = k//2
    if control:
        batches = [48 if label == "rg2" else 49]*7
        outer = (3158 if label == "rg2" else 1674)*k*k
        assert stat["outer_maps"] == outer
        assert stat["init_add"] == 7*sum(batches)*h*h
        names = [s for i in range(7) for s in (f"pack_{i}", "leaf", f"scatter_{i}")]
    else:
        if order == 16:
            batches = [144]*14+[104, 114]
            widths = [92, 68]*7 + [55, 55]
            live = 327
            assert stat["widths"] == [widths]*3
            assert stat["forward"] == [5027, 4726, 4726]
        else:
            batches = [144]*10+[136]*15+[120, 120, 130, 140]
            widths = [80]*10+[60]*10+[110]*5+[65, 65, 67, 67]
            live = 487
            assert stat["widths"] == widths and stat["batches"] == batches
            assert stat["order"] == order and stat["rank"] == 3990 and stat["live"] == live
            assert stat["forward"] == [8809, 8356, 8356]
        outer = (sum(stat["forward"])+sum(batches)-order**2)*k*k
        assert stat["linear"] == outer
        assert stat["map_words"] == (3*(order**2+sum(batches))+2*live+4*sum(widths))*k*k
        names = ["front0", "front1"]
        for i in range(len(batches)):
            names.extend((f"map0_{i}", f"map1_{i}", "leaf", f"adj{i}"))
        names.append("finish")
    assert names == [s["name"] for s in steps]
    rank = sum(batches)
    assert rank == {8: 336 if label == "rg2" else 343, 16: 2234, 20: 3990}[order]
    assert stat["tiles"] == 7*rank and stat["leaf"] == h
    assert stat["products"] == 7*rank*h**3
    assert k%32 == 0
    leaves = iter(batches)
    for s in steps:
        assert s["source"] == label+".metal"
        assert len(set(s["buffers"])) == len(s["buffers"]) and set(s["buffers"]) <= buffers.keys()
        if s["name"] == "leaf":
            count = next(leaves)
            assert s["threads"] == 32*count*(k//32)**2
            assert all(type(buffers[b]) is int and buffers[b] >= 4*count*k*k for b in s["buffers"])
        else:
            assert s["threads"] == k*k//(2 if control else 1)
    # Each 32x32 output group has 28 SIMD products per 16 inner coordinates.
    # Count 12 or 20 register input forms per iteration and 32 output forms
    # per group. Packing charges the discarded half of its sums too.
    groups = rank*(k//32)**2
    iterations = groups*(k//16)
    assert stat["products"] == iterations*28*8**3
    basis = {"cf": 2*n*n, "cb": 2*rank*k*k, "rsb": 2*rank*k*k}.get(label, 0)
    inner = 64*((12 if basis else 20)*iterations + 32*groups)
    assert (stat["basis_adds"], stat["inner_maps"]) == (basis, inner)
    assert stat["total"] == 2*stat["products"] + outer + inner + basis


def verify(d, n, seed):
    assert (d["cohort"], d["n"], d["seed"]) == ("basis", n, seed)
    assert d["integer"] is (n == 1024)
    plan, text, stats, blocks = bt.specification(n, "basis", seed)
    assert not blocks and set(stats) == set(plan["methods"]) == set(LABELS)
    assert set(text) == {label+".metal" for label in LABELS}
    assert d["stats"] == stats and d["sources"] == bt.pins()
    assert d["plan_sha256"] == prior.digest(json.dumps(plan, sort_keys=True))
    assert d["shaders"] == {p: prior.digest(src) for p, src in text.items()}
    hardware(d, plan, n)
    paired_order(d, plan, seed)
    outcomes(d, n)
    for label in LABELS:
        arithmetic(n, label, stats[label], plan["methods"][label], plan["buffers"])
    del text
    inputs = {k: sha256() for k in "ab"}
    for k, panel in ct.panels(n, seed, n == 1024):
        inputs[k].update(panel)
    assert d["inputs"] == {k: h.hexdigest() for k, h in inputs.items()}


def summarize(ds, candidate, reference):
    """Use median of paired fractional savings, preserving input boundaries."""
    n = ds[0]["n"]
    x, y = (ds[0]["stats"][label] for label in (candidate, reference))
    row = dict(n=n, candidate=candidate, reference=reference,
               inputs=len(ds), distribution="ternary" if n == 1024 else "gaussian",
               rounds=sum(len(d["order"]) for d in ds),
               shared_MiB=sum(ds[0]["buffer_bytes"].values())/2**20,
               candidate_leaf=x["leaf"], reference_leaf=y["leaf"],
               candidate_ops=x["total"], reference_ops=y["total"],
               ops_saved_pct=round(100*(1-x["total"]/y["total"]), 6))
    for i in range(3):
        row[f"input{i+1}_seed"] = ds[i]["seed"] if i < len(ds) else ""
    for key, clock in (("samples_ms", "gpu"), ("submit_ms", "wall")):
        pairs = [list(zip(d[key][candidate], d[key][reference], strict=True)) for d in ds]
        flat = [p for group in pairs for p in group]
        row[clock+"_candidate_ms"] = round(median(a for a, b in flat), 6)
        row[clock+"_reference_ms"] = round(median(b for a, b in flat), 6)
        row[clock+"_wins"] = sum(a < b for a, b in flat)

        def saved(group):
            return round(100*median(1-a/b for a, b in group), 6)

        row[clock+"_saved_pct"] = saved(flat)
        for i in range(3):
            row[f"{clock}_input{i+1}_pct"] = saved(pairs[i]) if i < len(pairs) else ""
    for key, label in (("candidate", candidate), ("reference", reference)):
        row[key+"_max_error"] = max(d["errors"][label]["relative_frobenius"] for d in ds)
    if len(ds) == 3:
        # Compare every statistic shared with the earlier complete cohorts.
        assert prior.summarize(ds, candidate, reference).items() <= row.items()
    return row


def audit(root, reports=(), partial=False):
    if not __debug__:
        raise RuntimeError("enable assertions")
    if reports:
        files = [p if p.is_file() else root/p for p in reports]
    else:
        files = sorted(root.glob("*.json"))
    expected = expected_files(any(p.name.startswith("basis-10240-") for p in files))
    paths = {p.name: p for p in files}
    assert paths and len(paths) == len(files), "missing or duplicate reports"
    assert paths.keys() <= expected.keys(), paths.keys() - expected.keys()
    if not (reports or partial):
        assert paths.keys() == expected.keys(), expected.keys() - paths.keys()
        assert not list(root.glob("*.partial"))
    groups = defaultdict(list)
    machines = set()
    for name, (n, seed) in expected.items():
        if name not in paths:
            continue
        d = json.loads(paths[name].read_bytes())
        verify(d, n, seed)
        machines.add(machine(d))
        groups[n].append(d)
    assert len(machines) == 1
    rows = []
    for ds in groups.values():
        for key in "ab":
            assert len({d["inputs"][key] for d in ds}) == len(ds)
        for key in ("sources", "stats", "shaders", "buffer_bytes"):
            assert all(d[key] == ds[0][key] for d in ds)
        rows.extend(summarize(ds, x, y) for x, y in PAIRS)
    return rows


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("reports", type=Path, nargs="*", help="individual basis-*.json paths")
    ap.add_argument("--directory", type=Path, default=ROOT)
    ap.add_argument("--partial", action="store_true", help="check all available reports")
    ap.add_argument("--check-summary", action="store_true",
                    help="also require byte agreement with the saved summary.csv")
    args = ap.parse_args()
    rows = audit(args.directory, args.reports, args.partial)
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    text = output.getvalue()
    if args.check_summary:
        assert (args.directory / "summary.csv").read_bytes() == text.encode()
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
