"""Compare two families with one entire input pair held out per fold.

Use the preserved GPU clocks of complete, interleaved FP32 GEMMs. Do not use
the held-out input or wall time to select either method. This is a retrospective
sensitivity check. Its folds share training runs.
"""
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
# directory, record prefix, orders, cyclic family, standard Strassen family
SERIES = [
    ("fragment", "fragments", (4096, 6144, 8192), ("late", "early", "both"),
     ("fixed3", "ss22142")),
    ("basis", "basis", (8192,), ("cyclic", "c2", "cf", "cb"),
     ("rs", "rs2", "rsb")),
    ("wide", "wide", (9216, 10240), ("wide", "wide_reg"),
     ("fixed3", "s4", "ss22142", "deep")),
]


EXTRA = {"basis": ("rg2",), "fragment": ("gs22142",), "wide": ("gs22142", "mps")}


def records(directory, prefix, n, labels):
    paths = sorted((HERE / f"{directory}-trials").glob(f"{prefix}-{n}-*.json"))
    assert len(paths) == 3
    data = []
    for path in paths:
        raw = path.read_bytes()
        d = json.loads(raw)
        assert (d["n"], d["cohort"], d["device"]) == (n, prefix, "Apple M5")
        assert path.name == f"{prefix}-{n}-{d['seed']}.json"
        assert not d["integer"] and not d["metal_fast_math"] and not d["mps_allow_reduced_precision"]
        assert d["profile"] is None and d["limit"] == 0.0002
        assert set(labels) <= set(d["labels"])
        count = len(d["labels"])
        assert len(d["order"]) == count
        for row in [*d["order"], *zip(*d["order"], strict=True)]:
            assert Counter(row) == Counter(d["labels"])
        adjacent = Counter((x,y) for row in d["order"] for x,y in zip(row,row[1:]))
        assert len(adjacent) == count*(count-1) and set(adjacent.values()) == {1}
        for label in labels:
            error = d["errors"][label]
            assert error["passed"] and error["entries"] == n*n
            assert error["relative_frobenius"] < d["limit"]
            for metric in ("samples_ms", "submit_ms"):
                v = d[metric][label]
                assert len(v) == count and all(0 < x < float("inf") for x in v)
        d["digest"] = sha256(raw).hexdigest()
        data.append(d)
    for key in ("a", "b"):
        assert len({d["inputs"][key] for d in data}) == 3
    assert len({d["seed"] for d in data}) == 3
    for key in ("os", "driver_sha256", "sources", "shaders", "stats", "labels"):
        assert all(d[key] == data[0][key] for d in data)
    return data


def choose(training, labels):
    # Break ties by method name, before consulting the held-out run.
    assert len(training) == 2
    return min(labels, key=lambda m: (median(t for d in training for t in d["samples_ms"][m]), m))


def summary(pairs):
    out = {"rounds": len(pairs)}
    for metric in ("gpu", "wall"):
        v = [p[metric] for p in pairs]
        out[metric+"_candidate_ms"] = round(median(a for a,b in v), 6)
        out[metric+"_reference_ms"] = round(median(b for a,b in v), 6)
        out[metric+"_saved_pct"] = round(100*median(1-a/b for a,b in v), 6)
        out[metric+"_wins"] = sum(a < b for a,b in v)
    return out


def evaluate(directory, prefix, n, cyclic, standard, family):
    controls = standard+EXTRA[directory]
    assert set(cyclic).isdisjoint(controls)
    data = records(directory, prefix, n, cyclic+controls)
    assert set(cyclic+controls) == set(data[0]["labels"])
    assert family in ("cyclic_vs_standard", "cyclic_vs_all_other", "combined_vs_standard")
    reference = controls if family == "cyclic_vs_all_other" else standard
    choices = cyclic
    if family == "combined_vs_standard":
        balanced = EXTRA[directory][0]
        assert balanced in ("rg2", "gs22142")
        choices += (balanced,)
    assert set(choices).isdisjoint(reference)
    all_pairs = []
    for i, test in enumerate(data):
        train = data[:i]+data[i+1:]
        assert all(d["seed"] != test["seed"] for d in train)
        a,b = (choose(train, labels) for labels in (choices, reference))
        pairs = [dict(gpu=(x,y), wall=(u,v)) for x,y,u,v in zip(
            test["samples_ms"][a], test["samples_ms"][b], test["submit_ms"][a],
            test["submit_ms"][b], strict=True)]
        yield dict(series=directory, n=n, family=family, seed=test["seed"], candidate=a, reference=b,
                   **summary(pairs), report_sha256=test["digest"])
        all_pairs.extend(pairs)
    yield dict(series=directory, n=n, family=family, seed="pooled", candidate="", reference="",
               **summary(all_pairs), report_sha256="")


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    rows = [row for folder, prefix, sizes, cyclic, standard in SERIES for n in sizes
            for family in ("cyclic_vs_standard", "cyclic_vs_all_other", "combined_vs_standard")
            for row in evaluate(folder, prefix, n, cyclic, standard, family)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
