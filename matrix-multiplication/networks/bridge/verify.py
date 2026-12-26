"""Check the two one-split studies and print pairs at equal multiplication counts.

Run with python3 -B -S verify.py. Use --csv for all checked columns.
The checks read stored runs and need neither NumPy nor GPU hardware.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SEEDS = (20261222, 20261223)
WIDTHS = (512, 1024, 2048)
PAIRS = (("direct", "shared"), ("independent", "shared"), ("direct", "independent"))

# Pin each host's sorted (q, width, seed) -> {a, b} SHA-256 manifest separately.
# Even at the same NumPy version the host streams need not be byte-identical.
INPUTS = {
    "M5": "8ec600d9ba33f140953655d4cf30e5eb5de055d9f190b5cec7559683981ab60f",
    "A6000": "bb3c48fe6c1f82928ba2f2521617d00533e25b33758537c82d8f8cff612ef7f4",
}


def checked_run(device, filename, table, *args):
    """Reuse the platform auditors in isolated interpreters to check both CSVs and raw cases."""
    path = HERE / filename
    root = HERE / ("metal" if device == "M5" else "cuda")
    command = [sys.executable, "-B", "-S", "audit.py", *args]
    result = subprocess.check_output(command, cwd=root, text=True)
    assert result == path.with_name(table).read_text()
    data = json.loads(path.read_bytes())
    assert data["device"] == {"M5": "Apple M5", "A6000": "NVIDIA RTX A6000"}[device]
    assert data["numpy"] == "2.4.4" and data["tolerance"] == 3e-5
    return data["cases"], list(csv.DictReader(io.StringIO(result)))


def index(device, *runs):
    cases, table, inputs = {}, {}, {}
    for records, rows in runs:
        for item in records:
            stream = item["q"], item["width"], item["seed"]
            assert inputs.setdefault(stream, item["inputs"]) == item["inputs"]
            key = (*stream, item["control"], item["candidate"])
            assert key not in cases
            cases[key] = item
        for row in rows:
            key = int(row["q"]), int(row["width"]), row["control"], row["candidate"]
            assert key not in table
            table[key] = row
    packed = json.dumps(sorted(inputs.items()), separators=(",", ":"), sort_keys=True).encode()
    assert hashlib.sha256(packed).hexdigest() == INPUTS[device], device
    return cases, table, inputs


def match():
    m5, metal, a = index(
        "M5",
        checked_run("M5", "metal/m5.json", "summary.csv", "--cuda-schedule"),
        checked_run("M5", "metal/m5-wide.json", "summary-wide.csv",
                    "--report", "m5-wide.json", "--cuda-schedule"),
    )
    gpu, cuda, b = index(
        "A6000", checked_run("A6000", "cuda/matched/raw.json", "summary.csv", "matched"))
    dense = (512, 1024, *(4*w for w in WIDTHS))
    expected = {(1, w, *PAIRS[0]) for w in dense} | {
        (16, w, *pair) for w in WIDTHS for pair in PAIRS}
    assert set(metal) == set(cuda) == expected
    assert set(m5) == set(gpu) == {
        (q, w, seed, x, y) for q, w, x, y in expected for seed in SEEDS}
    for key, case in m5.items():
        for name in ("n", "entries", "order", "counts"):
            assert case[name] == gpu[key][name], (key, name)
    for key, row in metal.items():
        assert row["rounds"] == cuda[key]["rounds"] == "16"
        for name in ("ops", "products", "workspace"):
            for role in ("control", "candidate"):
                field = role + "_" + name
                assert row[field] == cuda[key][field], (key, field)
    assert a.keys() == b.keys()
    equal = [(q, w, seed, side) for q, w, seed in a for side in "ab"
             if a[q, w, seed][side] == b[q, w, seed][side]]
    assert len(equal) == 4 and all(q == 1 and w < 2048 for q, w, _, _ in equal)
    return metal, cuda, len(equal), 2*len(a)


def comparisons(metal, cuda):
    for w in WIDTHS:
        # One dense product at width 4w and 64 cycle paths at width w.
        direct = (4*w)**3
        signed = 7*direct//8
        products = {"direct": direct, "shared": signed, "independent": signed}
        for q, width, pairs in ((1, 4*w, PAIRS[:1]), (16, w, PAIRS)):
            for x, y in pairs:
                key = q, width, x, y
                m = metal[key]
                assert int(m["control_products"]) == products[x]
                assert int(m["candidate_products"]) == products[y]
                if x == "independent":
                    assert int(m["control_ops"]) - int(m["candidate_ops"]) == 400*(w//2)**2
                row = dict(cycle_width=w, q=q, width=width, n=q*width, control=x, candidate=y,
                           rounds=m["rounds"])
                for field in ("products", "ops"):
                    for role in ("control", "candidate"):
                        label = role + "_" + field
                        row[label] = m[label]
                    row[field+"_saved_pct"] = m[field+"_saved_pct"]
                for host, device in (("m5", m), ("a6000", cuda[key])):
                    for clock in ("gpu", "wall"):
                        for field in ("control_ms", "candidate_ms", "saved_pct", "wins"):
                            label = clock + "_" + field
                            row[host+"_"+label] = device[label]
                yield row


def display(rows, same, total):
    print("Checked 28 seed/pair cases per device with four pairs of reversed rounds each.")
    print(f"Cross-device input SHA-256 matches {same}/{total} arrays and 0/24 below.")
    print("Each pairing uses identical inputs on its own device.")
    print("GPU ms are marginal medians. Savings use paired rounds and favor the second method.")
    print("L is cycle width. The matched dense side is 4L, the cycle order is 16L.\n")
    print(f"{'L':>4} {'order':>8}   {'control':>11} -> {'candidate':<11} {'ops saved':>9}"
          f" {'M5 ms':^18} {'saved':>8} {'wins':>5}  {'A6000 ms':^18} {'saved':>8} {'wins':>5}")
    for r in rows:
        def device(label):
            clock = label+"_gpu_"
            x, y = (float(r[clock+role+"_ms"]) for role in ("control", "candidate"))
            pct = float(r[clock+"saved_pct"])
            return f"{x:7.3f} -> {y:7.3f} {pct:+7.2f}% {int(r[clock+'wins']):2}/16"
        print(f"{r['cycle_width']:4} {r['n']:8}   {r['control']:>11} -> {r['candidate']:<11} "
              f"{float(r['ops_saved_pct']):7.4f}%  {device('m5')}  {device('a6000')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", action="store_true", help="print exact counts and both clocks")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions")
    m5, cuda, same, total = match()
    rows = list(comparisons(m5, cuda))
    if args.csv:
        out = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    else:
        display(rows, same, total)
