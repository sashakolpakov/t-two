"""Recheck a CUDA run and its paired summaries without importing a GPU library."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
from statistics import median

import schedule as s


def pins():
    paths = (s.HERE/"measure.py", Path(s.__file__), Path(s.bsr.__file__))
    return {p.name: s.digest(p.read_bytes()) for p in paths}


def check_counts(q, w, plans):
    """Check the schedule-derived counts against closed forms."""
    k = w//2
    a, b, c, t = (1, 1, 1, 1) if q == 1 else (2*q, 2*q, 3*q, 4*q)
    direct = (2*t*w-c)*w*w
    independent = (14*t*k + 15*t - 4*c)*k*k
    shared = (14*t*k + 5*(a+b) + c)*k*k
    assert independent-shared == 5*(3*t-a-b-c)*k*k
    for method, p in plans.items():
        record = s.counts(p)
        assert record["ops"] == dict(direct=direct, independent=independent, shared=shared)[method]
        assert record["products"] == (t*w**3 if method == "direct" else 7*t*k**3)
        assert record["additions"] == record["ops"]-record["products"]
        slots = dict(direct=0, independent=3*t, shared=a+b+c)[method]
        assert record["workspace_bytes"] == 28*slots*k*k


def verify(report, regenerate):
    assert report["source_sha256"] == pins()
    assert report["kernel_sha256"] == s.digest(s.kernel().encode())
    assert report["tf32"] is False and report["tolerance"] == s.LIMIT
    assert report["start"] < report["end"]
    inputs, outputs, groups = {}, {}, {}
    dense, cycle = report["dense"], report["cycle"]
    for sizes, maximum in ((dense, 8192), (cycle, 4096)):
        assert len(set(sizes)) == len(sizes)
        assert all(32 <= w <= maximum and w % 32 == 0 for w in sizes)
    for spec, row in zip(s.trials(dense, cycle), report["cases"], strict=True):
        q, w, seed, pair = spec
        assert (row["q"], row["width"], row["seed"], row["control"], row["candidate"]) == (
            q, w, seed, *pair)
        assert row["n"] == q*w and row["entries"] == (1 if q == 1 else 3*q)*w*w
        assert row["required_bytes"] == s.required_bytes(*spec) <= row["free_bytes_before"]
        assert row["warmups"] == 2 and row["order"] == s.orders(seed, pair)
        assert all(a == b[::-1] for a, b in zip(row["order"][::2], row["order"][1::2]))
        plans = {m: s.plan(q, w, seed, m) for m in pair}
        assert row["plan_sha256"] == s.plan_hash(plans)
        check_counts(q, w, plans)
        assert row["counts"] == {m: s.counts(p) for m, p in plans.items()}
        key = q, w, seed
        if regenerate and key not in inputs:
            import numpy as np
            inputs[key] = dict(zip("ab", map(s.digest, s.inputs(np, *key)), strict=True))
        assert set(row["inputs"]) == {"a", "b"}
        assert all(len(bytes.fromhex(v)) == 32 for v in row["inputs"].values())
        assert row["inputs"] == inputs.setdefault(key, row["inputs"])
        assert row["errors"] == row["replay"] and set(row["errors"]) == set(pair)
        for m, error in row["errors"].items():
            assert 0 <= error["relative_frobenius"] < s.LIMIT
            assert 0 <= error["max_absolute"] < math.inf
            assert len(bytes.fromhex(error["sha256"])) == 32
            assert error == outputs.setdefault((*key, m), error)
        for clock in ("gpu_ms", "wall_ms"):
            assert set(row[clock]) == set(pair)
            for ts in row[clock].values():
                assert len(ts) == 8 and all(0 < x < math.inf for x in ts)
        groups.setdefault((q, w, *pair), []).append(row)
    assert groups
    return groups


def summarize(key, cases):
    q, w, control, candidate = key
    assert {c["seed"] for c in cases} == set(s.SEEDS)
    row = dict(q=q, width=w, n=q*w, control=control, candidate=candidate, rounds=8*len(cases))
    x, y = (cases[0]["counts"][m] for m in (control, candidate))
    for field in ("ops", "products"):
        row["control_"+field] = x[field]
        row["candidate_"+field] = y[field]
        row[field+"_saved_pct"] = round(100*(x[field]-y[field])/x[field], 6)
    row.update(control_workspace=x["workspace_bytes"], candidate_workspace=y["workspace_bytes"])
    for clock in ("gpu", "wall"):
        a, b = ([v for c in cases for v in c[clock+"_ms"][m]] for m in (control, candidate))
        row[clock+"_control_ms"] = round(median(a), 6)
        row[clock+"_candidate_ms"] = round(median(b), 6)
        row[clock+"_saved_pct"] = round(100*median(1-y/x for x, y in zip(a, b, strict=True)), 6)
        row[clock+"_wins"] = sum(y < x for x, y in zip(a, b, strict=True))
    for role, m in (("control", control), ("candidate", candidate)):
        row[role+"_max_relative"] = max(c["errors"][m]["relative_frobenius"] for c in cases)
    return row


def summary(report, regenerate=False):
    groups = verify(report, regenerate)
    rows = [summarize(key, groups[key]) for key in sorted(groups)]
    stream = io.StringIO()
    out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    return stream.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--inputs", action="store_true", help="regenerate NumPy streams on the host")
    args = p.parse_args()
    if not __debug__:
        p.error("Enable assertions")
    table = summary(json.loads((args.directory/"raw.json").read_bytes()), args.inputs)
    assert table.encode() == (args.directory/"summary.csv").read_bytes()
    print(table, end="")
