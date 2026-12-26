"""Audit the seven selected dense orders offline and emit CSV in increasing order.

With no filenames, require the complete sweep beside this script. Explicit
higher-N.json paths allow auditing a subset. Only --inputs requires NumPy.
Repeat hash diagnostics go to stderr, leaving stdout suitable for cmp.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import selected
from selected import ag

HERE = Path(__file__).resolve().parent
ORDERS = (2048, 8192, 10240, 12288, 14336, 16384, 20480)
EXTRAS = {"higher.py", "bands.py", "plan_bank.py"}
PRIOR = {2048: "main-1-signed.json", 10240: "selected-10240.json"}


def check_pins(pins):
    """Check the whole sweep source set before projecting onto the common audit."""
    expected = selected.pins()
    extras = pins.keys() - expected.keys()
    assert EXTRAS <= extras, f"Missing sweep sources {sorted(EXTRAS - extras)}"
    for name in extras:
        assert not Path(name).is_absolute() and ".." not in Path(name).parts, name
        path = HERE/name
        assert path.suffix == ".py" and path.resolve() == path and path.relative_to(HERE).as_posix() == name
        expected[name] = sha256(path.read_bytes()).hexdigest()
    assert pins == expected, "Source hashes differ"


def selection(n):
    """Bind both sides to the formulas, including the H₆ minimizing depth."""
    assert n in ORDERS
    price, depth = selected.cycle_bound.reference(n, 6)
    if n == 2048:
        choice, best = selected.shared(1, n)
        assert price == best
        t, m = 16, 3
    else:
        choice = selected.dense(n)
        t, m = 32, 5
    leaf, rem = divmod(n, 2*t*t)
    assert rem == 0
    counts = ag.counts(1, t, leaf)
    assert choice == dict(n=n, split=0, core=n, t=t, m=m, leaf=leaf,
                          ops=counts["weighted"]["ops"])
    assert counts["m"] == m and (counts["signed"]["ops"], counts["depth"]) == (price, depth)
    maps = [counts[k] for k in ("alpha", "beta", "gamma")]
    assert (leaf, counts["weighted"]["gates_per_path"], *maps) == selected.shared_bound.grid(t, n)
    return choice, counts, maps


def verify(data, n, inputs=False):
    check_pins(data["source_sha256"])
    choice, counts, maps = selection(n)
    assert data["choice"] == choice and data["counts"] == counts and data["maps"] == maps
    assert (data["q"], data["t"], data["leaf"]) == (1, choice["t"], choice["leaf"])
    assert (data["control"], data["candidate"]) == ("signed", "weighted")
    assert data["seeds"] == list(ag.schedule.SEEDS) and data["rounds"] == 4
    # The common verifier checks each pair and its reversal, output replay,
    # precision, errors, both clocks, and all saved summary statistics.
    ag.verify(dict(data, source_sha256=ag.pins("signed")), regenerate=inputs)
    return ag.summarize(data)


def compare_prior(data, n):
    """A different valid output may reflect a change in summation order."""
    if n not in PRIOR:
        return
    path = HERE/PRIOR[n]
    if not path.is_file():
        print(f"{n}: no prior record {path.name}", file=sys.stderr)
        return
    old = json.loads(path.read_bytes())
    if n == 10240:
        assert old["source_sha256"] == selected.pins() and old["choice"] == data["choice"]
        old = dict(old, source_sha256=ag.pins("signed"))
    ag.verify(old)
    assert old["control"] == "signed" and old["counts"] == data["counts"]
    assert old["seeds"] == data["seeds"]
    changed = []
    for before, after in zip(old["cases"], data["cases"], strict=True):
        assert before["seed"] == after["seed"]
        for field, keys in (("inputs", ("a", "b")), ("errors", ("signed", "weighted"))):
            for key in keys:
                a, b = before[field][key], after[field][key]
                if field == "errors":
                    a, b = a["sha256"], b["sha256"]
                if a != b:
                    changed.append(field)
                    print(f"{n} seed {after['seed']} {key} SHA-256 differs from {path.name}: "
                          f"{a} -> {b}", file=sys.stderr)
    assert "inputs" not in changed, f"{n}: repeat input hashes differ"
    if not changed:
        print(f"{n}: input, signed and weighted hashes match {path.name}", file=sys.stderr)


def audit(paths, inputs=False):
    rows = {}
    for path in paths:
        data = json.loads(path.read_bytes())
        n = data["counts"]["n"]
        assert type(n) is int and n in ORDERS and path.name == f"higher-{n}.json", path
        assert n not in rows, f"Duplicate order {n}"
        summary = verify(data, n, inputs)
        compare_prior(data, n)
        rows[n] = dict(source=path.name, **summary)
    return [rows[n] for n in sorted(rows)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="*", type=Path)
    parser.add_argument("--inputs", action="store_true", help="regenerate both NumPy streams per seed")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions")
    rows = audit(args.records or [HERE/f"higher-{n}.json" for n in ORDERS], args.inputs)
    out = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)


if __name__ == "__main__":
    main()
