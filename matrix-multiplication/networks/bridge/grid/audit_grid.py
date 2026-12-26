"""Verify complete weighted-grid trials offline and emit a paired summary CSV."""
import argparse
import csv
import io
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"cuda"), str(HERE.parents[1]/"sparse")]
import schedule
from schedule import bsr
import weighted_cycle as wc

TOLERANCE = 0.003


def pins(control):
    paths = [HERE/name for name in ("run.py", "audit_grid.py", "stream.py")]
    if control == "signed":
        paths.append(HERE/"signed.py")
    paths += [Path(module.__file__) for module in (schedule, bsr, wc)]
    paths.extend(HERE.parents[1]/name for name in ("heavy.py","gauge_search.py"))
    base=HERE.parents[2]
    paths.extend(base/(name+".py") for name in (
        "centered","paired_six","shortened","sparse_grid","projected_grid","weighted_sections",
        "cycle_eight","cycle_shift","cycle_projection","cycle_alias","cycle_prune",
        "partial_lanes","cycle_weights"))
    return {str(p.relative_to(base)): schedule.digest(p.read_bytes()) for p in paths}


def orders(seed, control, rounds):
    """Extend bsr.orders to any positive even number of trials."""
    assert rounds >= 2 and rounds % 2 == 0
    rng = Random(seed)
    result = []
    for _ in range(rounds//2):
        pair = [control, "weighted"]
        rng.shuffle(pair)
        result.extend([pair, pair[::-1]])
    assert result[:8] == schedule.orders(seed, (control, "weighted"))[:rounds]
    return result


def counts(q, t, leaf):
    assert q in (1, 16) and t >= 4 and t % 2 == 0 and leaf > 0
    w = 2*t*t*leaf
    cycle = wc.layout(schedule.SEEDS[0])
    graph = (1, 1, 1, 1) if q == 1 else cycle
    a, b, paths, d = graph
    # weighted() checks its own cycle-specific identity. Transfer the map
    # prices and rank to the requested graph with the general cost formula.
    grid = wc.weighted(cycle, w, t)
    rank = grid["gates"]
    weighted = wc.cost(graph, leaf, rank, grid["alpha"], grid["beta"], grid["gamma"])
    assert weighted == grid["weighted_dense_ops" if q == 1 else "weighted_ops"]
    direct = wc.signed(graph, w, 0)
    assert direct == (2*paths*w-d)*w*w
    signed, depth = min((wc.signed(graph, w, j), j) for j in range(w.bit_length())
                        if w % (2**j) == 0)
    if w == 2048:
        assert depth == 8

    def bill(ops, gates, side):
        products = paths*gates*side**3
        assert 0 < products <= ops
        return dict(ops=ops, products=products, additions_and_scales=ops-products,
                    gates_per_path=gates, leaf=side)

    return dict(width=w, n=w*q, active_a=a, active_b=b, outputs=d, paths=paths,
                depth=depth, direct=bill(direct, 1, w), signed=bill(signed, 7**depth, w//2**depth),
                weighted=bill(weighted, rank, leaf), m=grid["m"],
                alpha=grid["alpha"], beta=grid["beta"], gamma=grid["gamma"])


def summarize(data):
    c = data["control"]
    count = data["counts"]
    rows = data["cases"]
    result = dict(q=data["q"], width=count["width"], n=count["n"], t=data["t"],
                  leaf=data["leaf"], control=c, candidate="weighted",
                  depth=count["depth"] if c == "signed" else 0,
                  seeds=len(rows), rounds=len(rows)*data["rounds"])
    for field in ("ops", "products"):
        x, y = count[c][field], count["weighted"][field]
        result["control_"+field] = x
        result["candidate_"+field] = y
        result[field+"_saved_pct"] = 100*(x-y)/x
    for role, m in (("control", c), ("candidate", "weighted")):
        result[role+"_workspace"] = max(r["workspace_bytes"][m] for r in rows)
        result[role+"_max_relative"] = max(r["errors"][m]["relative_frobenius"] for r in rows)
    for label in ("gpu", "wall"):
        x, y = ([v for r in rows for v in r[label+"_ms"][m]] for m in (c, "weighted"))
        result[label+"_control_ms"] = median(x)
        result[label+"_candidate_ms"] = median(y)
        result[label+"_saved_pct"] = 100*median(1-b/a for a, b in zip(x, y, strict=True))
        result[label+"_wins"] = sum(b < a for a, b in zip(x, y, strict=True))
    return result


def verify(data, regenerate=False):
    q, t, leaf, control = (data[x] for x in ("q", "t", "leaf", "control"))
    assert control in ("direct", "signed") and data["source_sha256"] == pins(control)
    assert data["start"] < data["end"] and data["tf32"] is False
    assert data["tolerance"] == TOLERANCE and 0 <= data["plan_ms"] < float("inf")
    count = counts(q, t, leaf)
    assert data["counts"] == count
    w = count["width"]
    seeds = data["seeds"]
    assert seeds and len(seeds) == len(set(seeds))
    for seed, row in zip(seeds, data["cases"], strict=True):
        assert row["seed"] == seed and row["warmups"] == 2
        assert row["order"] == orders(seed, control, data["rounds"])
        assert row["entries"] == count["outputs"]*w*w and 0 < row["norm"] < float("inf")
        assert set(row["inputs"]) == {"a", "b"}
        assert all(len(bytes.fromhex(v)) == 32 for v in row["inputs"].values())
        if regenerate:
            import numpy as np
            raw = schedule.inputs(np, q, w, seed)
            assert row["inputs"] == dict(zip("ab", map(schedule.digest, raw), strict=True))
        assert row["errors"] == row["replay"]
        for field in ("gpu_ms", "wall_ms", "workspace_bytes", "build_ms", "errors"):
            assert set(row[field]) == {control, "weighted"}
        for m, err in row["errors"].items():
            assert 0 <= err["relative_frobenius"] < TOLERANCE
            assert 0 <= err["max_absolute"] < float("inf") and len(bytes.fromhex(err["sha256"])) == 32
            assert row["workspace_bytes"][m] >= 0 and 0 <= row["build_ms"][m] < float("inf")
            for label in ("gpu_ms", "wall_ms"):
                values = row[label][m]
                assert len(values) == data["rounds"] and all(isfinite(v) and v > 0 for v in values)
    assert data["summary"] == summarize(data)
    return data["summary"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path, nargs="+")
    p.add_argument("--write", type=Path, help="write a fresh CSV instead of stdout")
    p.add_argument("--inputs", action="store_true", help="regenerate NumPy streams on this host")
    args = p.parse_args()
    if not __debug__ or (args.write and args.write.exists()):
        p.error("Enable assertions and use a fresh CSV path")
    rows = [dict(source=f.name, **verify(json.loads(f.read_bytes()), args.inputs)) for f in args.records]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if args.write:
        with args.write.open("x") as f:
            f.write(buf.getvalue())
    else:
        print(buf.getvalue(), end="")
