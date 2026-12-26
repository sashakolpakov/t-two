"""Paired GPU savings within the four-method small-block and dense trials."""
from collections import defaultdict
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import median


def _groups(net, source):
    groups = defaultdict(list)
    for case in json.loads((net / source).read_bytes())["cases"]:
        key = case["outer"], case["tile"], case["upper"]
        groups[key].append(case)
    return groups


def _table(net):
    table = {}
    with (net / "block-comparison.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["clock"] == "gpu":
                key = row["device"], int(row["order"]), row["suite"], row["right"], row["method"]
                if key in table:
                    raise ValueError(f"Duplicate table entry {key}")
                table[key] = row
    return table


def _times(cases, seeds, labels):
    if sorted(c["seed"] for c in cases) != list(seeds):
        raise ValueError("Unexpected or repeated seeds")
    times = {m: [] for m in labels}
    for case in cases:
        raw = case["gpu_raw"]
        if len(raw["order"]) != 8 or any(sorted(r) != sorted(labels) for r in raw["order"]):
            raise ValueError("Incomplete four-method rounds")
        for name in labels:
            sample = raw["samples_ms"][name]
            if len(sample) != 8 or not all(isfinite(t) and t > 0 for t in sample):
                raise ValueError(f"Invalid GPU samples for {name}")
            times[name].extend(sample)
    return times


def rows(net: Path):
    """Use the CSV's published precision for the sweep and raw samples for pair wins."""
    table = _table(net)
    for device, direct in (("M5", "dense_mps"), ("A6000", "dense_cublas")):
        suffix = device.lower() + ".json"
        sweep = ("structured-m5.json", "structured-m5-large.json") if device == "M5" else (
            "structured-a6000.json",)
        trials = [(s, "Sweep") for s in sweep] + [
            ("band-" + suffix, "Two bands"), ("thirteen-" + suffix, "Fresh inputs"),
            ("triangle-" + suffix, "Triangle trial")]
        for path, session in trials:
            fresh = session == "Fresh inputs"
            seeds = (29601, 29602, 29603) if fresh else (29511, 29513)
            for (q, k, upper), cases in _groups(net, path).items():
                dense = upper is None
                band = session == "Two bands"
                n = q*k
                if any(c["order"] != n or (c.get("right_mask") == "band") != band for c in cases):
                    raise ValueError(f"Unexpected geometry in {path}")
                product = "TT" if band else "GG" if dense else "TU" if upper else "TG"
                counts = {m: x["block_products"] for m,x in cases[0]["maps"].items()}
                names = {"dense_mps": "MPS", "dense_cublas": "cuBLAS",
                         "dense_strassen": "One Strassen level", "tetrahedron": "Tetrahedron",
                         "bilr": "BILR", "triangle": "Equilateral (13 products)"}
                if not dense:
                    names["structured"] = f"Signed ({counts['structured']} products)"
                    names["masked_classical"] = f"{counts['masked_classical']} paths"
                times = _times(cases, seeds, [*counts, direct])
                candidates = ("tetrahedron", "bilr") if dense else ("structured",)
                if session == "Triangle trial":
                    candidates += ("triangle",)
                for candidate in candidates:
                    for control, column in (("masked_classical", "vs_path_pct"),
                                            ("dense_strassen", "vs_strassen_pct"),
                                            (direct, "vs_direct_pct"), ("structured", None)):
                        if control not in times or (column is None and candidate != "triangle"):
                            continue
                        a,b = times[candidate], times[control]
                        pct = 100*median(1-x/y for x,y in zip(a,b,strict=True))
                        wins = sum(x < y for x,y in zip(a,b,strict=True))
                        cms, bms = median(a), median(b)
                        source = path
                        if session == "Sweep":
                            source = "block-comparison.csv"
                            key = (device, n, "dense" if dense else "structured",
                                   "upper" if upper else "dense")
                            ca, cb = table[key+(candidate,)], table[key+(control,)]
                            if (round(pct,6) != float(ca[column]) or int(ca["rounds"]) != len(a)
                                    or round(cms,7) != float(ca["median_ms"])
                                    or round(bms,7) != float(cb["median_ms"])):
                                raise ValueError(f"Table and raw paired samples differ at {key}")
                            pct, cms, bms = float(ca[column]), float(ca["median_ms"]), float(cb["median_ms"])
                        yield dict(family="Small dense" if dense else "Small blocks", device=device,
                                   n=n, product=product, candidate=names[candidate], control=names[control],
                                   session=f"{session} (q={q}, k={k})", pct=pct, rounds=len(a), wins=wins,
                                   candidate_ms=cms, control_ms=bms, source=source)
