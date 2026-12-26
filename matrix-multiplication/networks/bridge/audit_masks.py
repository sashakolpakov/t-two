"""Read-only check of the ten-block TG, TU and TT experiments and their arithmetic.

Run python3 -B -S audit_masks.py. No device, arrays or installed packages are needed.
The two input hashes are compared across controls on each host. No samples are redrawn.
"""
import csv
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

NET = Path(__file__).resolve().parent.parent
# The hardware runners import NumPy for live tests. Import only their pure plan
# and audit routines here. The empty module exposes no array or numerical API.
with patch.object(sys, "path", [str(NET), str(NET.parent), *sys.path]), \
     patch.dict(sys.modules, numpy=ModuleType("numpy")):
    import check_masked_pairs as paired
    import cycle_bound
    import heavy
    import hexagon_masks as masks
    import hexagon_masks_cuda as cuda
    import hexagon_masks_metal as metal
    import hexagon_paths_metal as paths
    import mask_tradeoffs as trade
    import rank_duel
    import weighted_bound as weighted


LABEL = {"general": "TG", "upper": "TU", "tridiagonal": "TT"}
PROBLEMS = (("M5", 10240), ("A6000", 10240), ("A6000", 20480))
CONTROLS = ("hs2", "masked_classical")
ARCHIVE = {10240: "cuda-trials/a6000-0-20261222.json",
           20480: "cuda-scaling/n20480-20261222.json"}


def selection(mask):
    """Check each row pair and also expand the combined tensor against an independent mask."""
    paths_by_row = list(masks.groups(mask, False))
    signed_by_row = list(masks.groups(mask, True))
    cases = {"masked_classical": paths_by_row, "structured": signed_by_row}
    support = {(i, h, j) for i, h, j in product(range(10), repeat=3)
               if abs(i-h) <= 1 and (mask == "general" or (mask == "upper" and j >= h)
                                      or (mask == "tridiagonal" and abs(j-h) <= 1))}
    n = len(support)
    d = len({(i, j) for i, _, j in support})
    sizes = {label: list(map(len, groups)) for label, groups in cases.items()}
    m = n - sum(sizes["structured"])
    # The DP enumerates even subsets of common columns at each adjacent inner pair.
    optimum = trade.masked(10, mask)
    assert (n, n-m) == optimum[4:6]
    # Reconstruct the actual selected cubes in the order used to emit the seven gates.
    for g, signed in enumerate(signed_by_row):
        pair = (2*g, 2*g+1)
        columns = {"general": range(10), "upper": range(2*g+1, 10), "tridiagonal": pair}[mask]
        tiles = [(pair, pair, col) for col in zip(columns[::2], columns[1::2])]
        subset = {p for p in support if p[0] in pair}
        assert signed == list(trade.pack_gates(subset, tiles))
    for label, groups in cases.items():
        assert len(groups) == 5 and max(sizes[label]) <= 60
        assert all(i//2 == group for group, gates in enumerate(groups)
                   for _, _, out in gates for i, _ in out)
        full = [gate for gates in groups for gate in gates]
        trade.sm.check_gates(full, None, support)
        if label == "structured":
            assert trade.price(full) == (n-d+14*m, n+24*m) == optimum[6:8]
        else:
            assert len(full) == n and trade.price(full) == (n-d, n)
    batches = zip(sizes['masked_classical'], sizes['structured'], strict=True)
    assert [a-b for a, b in batches] == {
        "general": [5]*5, "upper": [4, 3, 2, 1, 0], "tridiagonal": [1]*5}[mask]
    return n, d, m, sizes


def metal_record(mask, seed, control, sizes):
    runner = metal if control == "hs2" else paths
    record = paired.read(runner.OUTPUT/f"m5-10240-{mask}-{seed}.json")
    plan, shaders, stats, _ = runner.specification(mask, seed)
    assert (record["device"], record["n"], record["cohort"]) == ("Apple M5", 10240, mask)
    assert record["plan_sha256"] == metal.live.plan_digest(plan)
    assert record["order"] == plan["order"] and record["warmups"] == 1
    digest = metal.sm.digest
    assert record["driver_sha256"] == digest(metal.live.engine.dv.driver_source().encode())
    assert record["shaders"] == {key: digest(src.encode()) for key, src in shaders.items()}
    assert record["sources"] == runner.sources() and record["stats"] == stats
    assert record["buffer_bytes"] == dict(plan["buffers"], a=4*10240**2, b=4*10240**2)
    assert not record["metal_fast_math"] and not record["mps_allow_reduced_precision"]
    for method in (control, "structured"):
        error = record["errors"][method]
        assert error["passed"] and error["entries"] == 10240**2
        assert error["sha256"] == record["warmup_hashes"][method]
        if method in sizes:
            gemms = [s["gemm"] for s in plan["methods"][method] if "gemm" in s]
            assert gemms == [[1024, 1024, 1024, count] for count in sizes[method]]
    return record


def measurements(device, order, mask, sizes):
    """Recompute all paired rows from the 36 original two-method receipts."""
    common = {}
    for control in CONTROLS:
        records = []
        for seed in masks.SEEDS:
            if device == "M5":
                r = metal_record(mask, seed, control, sizes)
                signature = r["inputs"], r["warmup_hashes"]["structured"]
            else:
                r = paired.read(paired.CUDA/f"{order}-{mask}-{seed}-{control}.json")
                sources = paired.read(NET.parent/ARCHIVE[order])["sources"]
                paired.cuda_audit(order, mask, seed, control, r, sources,
                                  2090074112*(order//10240)**2)
                for name, counts in sizes.items():
                    groups = cuda.group_plans(order, mask, name == "structured")
                    assert [count for count, _ in groups] == counts
                signature = r["hashes"], r["errors"]["structured"], r["norm"]
            assert signature == common.setdefault(seed, signature)
            records.append(r)
        with patch.dict(sys.modules, rank_duel=rank_duel):
            yield from paired.summarize(device, order, mask, control, records)


def savings(n, d, m, k, inner, control):
    price = (n-m)*inner + (n-d+14*m)*k*k
    ref = n*control + (n-d)*k*k
    return price, ref, 1-Fraction(price, ref)


def theory(mask, n, d, m, rows):
    """Reprice each §16 grid and the uniform bound at the left endpoint."""
    result = []
    for k, t in ((1024, 16), (2048, 16), (4096, 16), (8192, 32), (8192, None)):
        h, depth = cycle_bound.reference(k)
        if t is None:
            kind = "uniform_from"
            upper = paired.read(NET/"weighted-bound.json")["peaks"]["18"][0]
            assert upper["upper_basis_points"] == weighted.UPPER == 7527
            u = Fraction(weighted.UPPER, 10000)*h
        else:
            kind = "weighted"
            leaf, remainder = divmod(k, 2*t*t)
            assert not remainder
            u, products = weighted.weighted(t, leaf)
            grid = heavy.circuit(t, leaf)
            assert (u, products) == (grid["cost_m_above_one"], grid["products"])
        price, ref, saving = savings(n, d, m, k, u, h)
        row = rows[mask, k, kind]
        if t:
            assert (t, leaf, depth) == tuple(int(row[f]) for f in ("t", "leaf", "strassen_depth"))
        fields = ("order", "paths", "destinations", "packed", "inner_cost_bound",
                  "total_bound", "reference_lower_bound", "guaranteed_saving_basis_points")
        assert tuple(Fraction(row[f]) for f in fields) == (
            10*k, n, d, n-m, u, price, ref, int(10000*saving))
        result.append(int(10000*saving)/100)
    return result


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert masks.Q == 10 and masks.SEEDS == (20261222, 20261223)
    bills = {mask: selection(mask) for mask in LABEL}
    observed = [row for device, order in PROBLEMS for mask in LABEL
                for row in measurements(device, order, mask, bills[mask][3])]
    with paired.TABLE.open() as f:
        archived = list(csv.DictReader(f))
    assert [{k: str(v) for k, v in r.items()} for r in observed] == archived
    with (NET/"hexagon-bounds.csv").open() as f:
        bounds = {(r["right"], int(r["block"]), r["bound"]): r for r in csv.DictReader(f)}
    print("Verified 36 two-method runs and both clocks against masked-pairs.csv.")
    print("§8 optimum among independent signed cubes and individual paths")
    print("TG, TU and TT multiply a tridiagonal left factor by general, upper and tridiagonal factors.")
    print("     paths  outputs  cubes  products  block adds    five signed batches")
    for mask, (n, d, m, sizes) in bills.items():
        print(f"{LABEL[mask]} {n:7} {d:8} {m:6} {n-m:9} {n-d+14*m:11}    {sizes['structured']}")
    print("\nWhole-block GEMMs. Signed vs admissible paths, 16 paired rounds per row.")
    print("             order     ops saved   GPU saved    wins   wall saved")
    for r in observed:
        if r["seed"] != "pooled" or r["control"] != "masked_classical":
            continue
        mask, order = r["right"], r["order"]
        k = order//10
        leaf = (2*k-1)*k*k
        _, _, saving = savings(*bills[mask][:3], k, leaf, leaf)
        print(f"{r['device']:5} {LABEL[mask]} {order:8,} {float(saving):12.3%} "
              f"{r['gpu_saved_pct']:10.2f}% {r['gpu_wins']:4}/16 {r['wall_saved_pct']:10.2f}%")
    print("\n§16 weighted inner circuits vs independent H(k) trees. Arithmetic bounds only.")
    print("Block side k     1024     2048     4096     8192   all k >= 8192")
    for mask, (n, d, m, _) in bills.items():
        values = theory(mask, n, d, m, bounds)
        print(f"{LABEL[mask]:12}" + "".join(f"{x:8.2f}%" for x in values))
    print("Last column applies the archived 0.7527 bound at k=8192.")


if __name__ == "__main__":
    main()
