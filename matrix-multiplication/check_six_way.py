"""Verify saved six-way plans, source, input hashes and complete-round summaries."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import redirect_stdout
import csv
import json
from pathlib import Path
from statistics import median
import sys

import catalogue
import check_gemm
import check_printed
import four_left
import rank_duel as rd
from six_way import CYCLES, LABELS, SEEDS, SIZES, specification
import stream_gemm as sg
import tile_bench as tb
import vendor_gemm as vg


def read(n, seed, source):
    d = json.loads((sg.HERE/"six-way"/f"{seed}-{n}.json").read_bytes())
    assert d["seed"] == seed+n and d["n"] == n and d["cycles"] == CYCLES
    assert d["labels"] == LABELS and d["warmups"] == 1 and d["warmup_order"] == sorted(LABELS)
    assert d["build"] == vg.BUILD and d["device"] == "Apple M5" and d["start"] < d["end"]
    assert d["threads_per_threadgroup"] == 256
    assert not d["metal_fast_math"] and not d["mps_allow_reduced_precision"]
    assert d["archive"] == catalogue.CATALOGUE[4][1] == sg.digest(source)
    names = rd.SOURCES + rd.LILLE + ("balanced_duel.py", "six_way.py")
    assert d["sources"] == {k:sg.digest(sg.HERE/k) for k in names}
    plan, code, stats = specification(n, LABELS, n+seed, CYCLES, source)
    assert d["plan_sha256"] == tb.digest(json.dumps(plan, sort_keys=True))
    assert d["shaders"] == {k:tb.digest(text) for k,text in code.items()}
    assert d["stats"] == stats
    assert d["buffer_bytes"] == {k:4*n*n if isinstance(v,str) else v for k,v in plan["buffers"].items()}
    assert sum(d["buffer_bytes"].values()) <= 1356*2**20
    assert d["inputs"] == check_gemm.inputs(n, n+seed, True)
    check_gemm.errors(d, LABELS)
    assert d["summary"] == rd.summarize(d)
    rounds = d["order"]
    assert rounds == plan["order"] and len(rounds) == 12
    assert all(Counter(r) == Counter(LABELS) for r in rounds)
    assert all(Counter(col) == Counter({k:2 for k in LABELS}) for col in zip(*rounds))
    assert Counter((x,y) for r in rounds for x,y in zip(r,r[1:])) == Counter(
        {(x,y):2 for x in LABELS for y in LABELS if x != y})
    for name, linear in zip(LABELS, (0,198,1674,1476,3158,4022), strict=True):
        row = d["stats"][name]
        m = row["leaf"]
        leaves = row["groups"]*row["batch"]
        assert row["products"] == leaves*m**3 and row["linear"] == linear*m*m
        assert row["total"] == (leaves*(2*m-1) + linear)*m*m
    return d


def summarize(out, rows, tag):
    n = rows[0]["n"]
    for clock in ("samples_ms", "submit_ms"):
        values = {k:[x for row in rows for x in row[clock][k]] for k in LABELS}
        for method in LABELS:
            xs = values[method]
            base = [n, tag, clock, method, len(xs), f"{median(xs):.6f}"]
            for ref in ("fixed3", "transported", "mps"):
                paired = [100*(1-x/y) for x,y in zip(xs,values[ref],strict=True)]
                base += [f"{median(paired):.6f}", sum(x>0 for x in paired)]
            err = [r["errors"][method]["relative_frobenius"] for r in rows]
            rel = [100*(1-e/r["errors"]["fixed3"]["relative_frobenius"])
                   for e,r in zip(err,rows,strict=True)]
            out.writerow(base + [f"{x:.10g}" for x in (min(err), max(err), min(rel), max(rel))])


def historical(rows):
    n = rows[0]["n"]
    prior = [json.loads((sg.HERE/f"balanced-{prefix}{n}.json").read_bytes())
             for prefix in ("","repeat-")]
    all_rows = prior + rows
    assert len({r["seed"] for r in all_rows}) == 4
    for k in ("g3.metal", "fixed3.metal"):
        assert len({r["shaders"][k] for r in all_rows}) == 1
    for clock in ("samples_ms","submit_ms"):
        paired = [100*(1-x/y) for r in all_rows
                  for x,y in zip(r[clock]["g3"],r[clock]["fixed3"],strict=True)]
        assert len(paired) == 56
        print(n, clock, "G vs S3 across both protocols", median(paired),
              "wins", sum(x>0 for x in paired), "/", len(paired), file=sys.stderr)


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    args = ap.parse_args()
    if not __debug__:
        ap.error("enable assertions")
    with redirect_stdout(sys.stderr):
        slots = check_printed.circuits()
        check_printed.verify(slots)
        for tape, slot in zip(rd.archive(args.source)["g"], slots, strict=True):
            assert [tuple(2*x for x in v) for v in four_left.vectors(tape)] == slot
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("order seed clock method rounds median_ms vs_S3_pct wins_vs_S3 "
                 "vs_T3_pct wins_vs_T3 vs_MPS_pct wins_vs_MPS "
                 "min_error max_error min_error_cut_vs_S3_pct max_error_cut_vs_S3_pct".split())
    fingerprints = set()
    for n in SIZES:
        with redirect_stdout(sys.stderr):
            rows = [read(n, seed, args.source) for seed in SEEDS]
        for seed,row in zip(SEEDS, rows, strict=True):
            fingerprints.add(tuple(sorted(row["inputs"].items())))
            summarize(out, [row], seed)
        summarize(out, rows, "both")
        if n in (4096,6144,8192):
            historical(rows)
    assert len(fingerprints) == len(SIZES)*len(SEEDS)


if __name__ == "__main__":
    main()
