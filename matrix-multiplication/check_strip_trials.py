"""Audit the row-strip records on CPU and print all 28 paired comparisons.

Use --partial for completed runs only, or --check-summary for the full cohort.
Hardware products are checked against preserved full-layout warmup hashes.
"""
from argparse import ArgumentParser
import csv
from datetime import datetime
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
import re
import sys
from unittest.mock import patch

import check_quad_trials as cq
import strip_trials as st

HERE = Path(__file__).resolve().parent
ROOT = HERE / "strip-trials"
LABELS = cq.LABELS
WIDTHS = [80]*10+[60]*10+[110]*5+[65, 65, 67, 67]


def expected_files():
    assert st.qm.LABELS == LABELS and len(cq.PAIRS) == 28
    assert st.ORDERS == {1280: cq.cb.OFFSETS[:1], 10240: cq.cb.OFFSETS}
    return {f"strip-{n}-{n+off}.json": (n, n+off)
            for n, offsets in st.ORDERS.items() for off in offsets}


def allocation(plan, n):
    k = n//20
    bands = 2 if n == 1280 else 4
    full, strip = 4*k*k, 4*k*k//bands
    pool = sorted([387*full, 144*full, 487*strip, 487*strip, 144*strip, 144*strip],
                  reverse=True)
    expected = dict(a="a", b="b", out=4*n*n)
    expected.update({f"tmp{j}": size for j, size in enumerate(pool)})
    assert plan["buffers"] == expected
    sizes = dict(expected, a=4*n*n, b=4*n*n)
    assert sum(sizes.values()) == {1280: 2362*16384, 10240: 4093*524288}[n]
    return sizes


def hardware(d, sizes, n):
    assert d["buffer_bytes"] == sizes
    total = sum(sizes.values())
    assert total <= min(d["recommended_max_working_set_bytes"], 3000*2**20)
    assert (50 if total > 2**31 else 25) <= d["free_pct_before"] <= 100
    assert d["device"] == "Apple M5" and d["os"] and d["numpy"]
    assert d["threads_per_threadgroup"] == 256 and d["max_threadgroup_memory_bytes"] == 32768
    assert d["metal_fast_math"] is False and d["mps_allow_reduced_precision"] is False
    assert d["pair_positions"] == [(i&17) | ((i&6)<<1) | ((i&8)>>2) for i in range(32)]
    assert d["build"] == st.ct.rd.vg.BUILD[:-1] + ["native.mm"]
    assert d["driver_sha256"] == cq.cb.prior.digest(st.dt.dv.driver_source(False))
    assert d["timing"] == "GPU command buffer end minus start time, milliseconds"
    assert d["submit_timing"] == (
        "Monotonic wall milliseconds from command buffer creation through completion")
    t0, t3 = (datetime.fromisoformat(d[x]).timestamp() for x in ("start", "end"))
    t1, t2 = d["measured_start_unix"], d["measured_end_unix"]
    vm = d["vm_samples"]
    assert vm[0][0] <= t0 < t1 < t2 < t3 <= vm[-1][0]
    assert vm[0][1] == 1 and all(math.isfinite(t) and v in (1, 2, 4) for t, v in vm)
    assert all(a[0] < b[0] for a, b in zip(vm, vm[1:]))
    if n == 10240:
        assert any(t1 <= t <= t2 for t, _ in vm)
    elapsed = sum(map(sum, d["submit_ms"].values()))/1000
    assert -0.001 < t2-t1-elapsed < 1.0


def full_layouts(d):
    """Only compare methods present on the same inputs. No cross-session clocks."""
    n, seed = d["n"], d["seed"]
    paths = [HERE / "quad-trials" / f"quad-{n}-{seed}.json"]
    if n == 1280:
        assert paths[0].is_file(), paths[0]
    else:
        paths += [HERE / folder / f"basis-{n}-{seed}.json"
                  for folder in ("deferred-trials", "basis-pressure", "basis-trials")]
    for path in paths:
        if not path.exists():
            continue
        old = json.loads(path.read_bytes())
        quad = path.name.startswith("quad-")
        assert old["cohort"] == ("quad" if quad else "basis")
        for key in ("n", "seed", "integer", "inputs", "device", "pair_positions",
                    "metal_fast_math", "mps_allow_reduced_precision", "limit"):
            assert old[key] == d[key], (path, key)
        common = set(LABELS).intersection(old["labels"])
        assert common == (set(LABELS) if quad else {"rs2", "rg2", "c2"})
        if quad:
            assert old["order"] == d["order"]
        for name in common:
            prior = old["errors"][name]
            assert prior["entries"] == n*n and prior["passed"] is True
            assert prior["sha256"] == d["warmup_hashes"][name], (path, name)
            if "warmup_hashes" in old:
                assert old["warmup_hashes"][name] == prior["sha256"]
            stat = d["stats"][name]
            assert old["stats"][name]["total"] + stat.get("extra_ops", 0) == stat["total"]


def dispatch(step, name, buffers, threads, params=None):
    assert step["name"] == name and step["threads"] == threads
    assert step["buffers"] == buffers and step.get("params") == params


def controls(n, label, steps, sizes):
    """One full B pack and an exact partition of the original A and C rows."""
    k = n//8
    bands = 5 if n == 1280 else 4
    rows = k//bands
    count = 49 if cq.FAMILY[label] == "standard" else 48
    x, y, z = steps[2]["buffers"]
    assert len({x, y, z}) == 3 and all(p.startswith("tmp") for p in (x, y, z))
    assert sizes[y] >= 4*count*k*k and min(sizes[x], sizes[z]) >= 4*count*k*rows
    actions = iter(steps)
    for i in range(7):
        dispatch(next(actions), f"pack_y_{i}", ["b", y], k*k//2)
        for first in range(0, k, rows):
            offset = [first*n//2]
            dispatch(next(actions), f"pack_x_{i}", ["a", x], rows*k//2, offset)
            dispatch(next(actions), "leaf", [x, y, z], count*rows*k//32)
            dispatch(next(actions), f"scatter_{i}", [z, "out"], rows*k//2, offset)
    assert next(actions, None) is None


def maps(code, k, rows, square, counts):
    """Verify the packed Y cut and count every suffix gate from the shader."""
    matches = re.findall(r"kernel void (front[01]|map[01]_\d+|adj\d+|finish)"
                         r"\([^{}]*\)\s*\{([^{}]*)\}", code)
    bodies = dict(matches)
    assert len(bodies) == len(matches) == 90
    area = k*k
    index = "dst" if square else "i"
    # Five full blocks fit in the last quarter of each 20*k by k band.
    # No earlier output strip reaches any of these 100 intervals.
    assert k-rows <= 3*k//4
    spare = {(20*j+15+i)*area for j in range(20) for i in range(5)}
    main = set(range(0, 387*area, area))
    assert len(spare) == 100 and max(spare)+area == (20*k)**2
    for side, ptr, offsets in (("front1", "spare", spare), ("front1", "y", main),
                              ("front0", "y", set(range(0, 487*rows*k, rows*k)))):
        stores = re.findall(rf"\b{ptr}\[(\w+)\+(\d+)u\]=", bodies[side])
        assert len(stores) == len(offsets), (side, ptr, "stores", len(stores), len(offsets))
        assert {(j, int(v)) for j, v in stores} == {(index, o) for o in offsets}, (
            side, ptr, "wrong packed index or offset", index)
    repeated = 0
    spare_readers = set()
    for j, (width, count) in enumerate(zip(WIDTHS, counts, strict=True)):
        body = bodies[f"map1_{j}"]
        repeated += body.count("float w")
        reads = re.findall(r"\b(x|spare)\[i\+(\d+)u\]", body)
        assert len(reads) == len(set(reads)) == width
        for p, raw in reads:
            assert int(raw) in (main if p == "x" else spare)
            if p == "spare":
                spare_readers.add(j)
        outputs = re.findall(r"\by\[i\+(\d+)u\]=", body)
        assert sorted(map(int, outputs)) == [i*area for i in range(count)]
    assert repeated == 6738 and repeated + bodies["front1"].count("float w") == 8356
    return repeated, spare_readers


def cyclic(n, label, s, steps, sizes, code):
    """Check the full Y cut, the repeated Y suffix and the per-strip routing."""
    k = n//20
    bands = 2 if n == 1280 else 4
    rows, area = k//bands, k*k
    assert (s["strips"], s["strip_rows"]) == (bands, rows)
    assert (s["rank"], s["order"], s["live"]) == (3990, 20, 487)
    assert s["widths"] == WIDTHS and s["batches"] == cq.BATCHES
    assert s["forward"] == [8809, 8356, 8356]
    joins = 270 if label == "cp" else 0
    counts = s["output_batches"] if joins else cq.BATCHES
    assert len(counts) == 29 and sum(counts) == 3990-joins
    if joins:
        assert s["pairs_per_slot"] == joins and s["unique_per_slot"] == sum(counts)
        assert s["decoded_tiles"] == 7*sum(counts) and s["paired_tiles"] == 7*joins
    repeated, reads = maps(code, k, rows, label in cq.SQUARE, counts)
    extra = repeated * (bands-1) * area
    assert s["extra_ops"] == extra
    assert s["linear"] == (29111-joins)*area + extra
    words = 23000 - 3*joins + (bands-1)*(sum(WIDTHS)+sum(counts))
    assert s["map_words"] == words*area

    ca, cb, cc = steps[1]["buffers"][1], steps[0]["buffers"][1], steps[-1]["buffers"][0]
    x, y, z = steps[4]["buffers"]
    scratch = {ca: 487*rows*k, cb: 387*area, cc: 487*rows*k,
               x: 144*rows*k, y: 144*area, z: 144*rows*k}
    assert len(scratch) == 6 and all(key.startswith("tmp") and sizes[key] == 4*v
                                     for key, v in scratch.items())
    actions = iter(steps)
    dispatch(next(actions), "front1", ["b", cb, "out"], area)
    for first in range(0, k, rows):
        origin = [first*n]
        dispatch(next(actions), "front0", ["a", ca], rows*k, origin)
        for j, count in enumerate(counts):
            dispatch(next(actions), f"map0_{j}", [ca, x], rows*k)
            sources = [cb, y] + (["out"] if j in reads else [])
            dispatch(next(actions), f"map1_{j}", sources, area)
            mid = next(actions)
            params = None
            if count != cq.BATCHES[j]:
                params = mid["params"]
                assert len(params) == count and params == steps[4+4*j]["params"]
                assert count + sum(word >> 16 != 65535 for word in params) == cq.BATCHES[j]
            dispatch(mid, "path_leaf" if params else "leaf", [x, y, z], count*rows*k//32, params)
            dispatch(next(actions), f"adj{j}", [z, cc], rows*k)
        dispatch(next(actions), "finish", [cc, "out"], rows*k, origin)
    assert next(actions, None) is None


def arithmetic(n, label, s, steps, sizes, code):
    family = cq.FAMILY[label]
    control = family != "cyclic"
    rank = {"standard": 343, "balanced": 336, "cyclic": 3990}[family]
    k = n//(8 if control else 20)
    for step in steps:
        assert step["source"] == label+".metal"
    if control:
        controls(n, label, steps, sizes)
        outer = (1674 if family == "standard" else 3158)*k*k
        assert s["outer_maps"] == outer and not s.get("extra_ops")
    else:
        cyclic(n, label, s, steps, sizes, code)
        outer = s["linear"]
    # Partitioning output rows preserves every complete K loop. CP shares
    # 270 decodes and the two-pass square initializes only its first 21 MACs.
    square = label in cq.SQUARE
    h = k//(4 if square else 2)
    tiles = rank*(49 if square else 7)
    assert (s["leaf"], s["tiles"], s["products"]) == (h, tiles, tiles*h**3)
    if square:
        basis = 4*(rank*k*k if control else n*n)
        close = 54 if label == "ctp" else 82
        inner = rank*h*h*(66*(k//32)+close)
        assert s["init_add"] == (21 if label == "ctp" else 49)*rank*h*h
    else:
        basis = 0
        unique = rank - (270 if label == "cp" else 0)
        inner = h*h*(rank*10*(k//32)+8*unique)
        if control:
            assert s["init_add"] == tiles*h*h
    assert s.get("basis_adds", 0) == basis and s["inner_maps"] == inner
    assert s["total"] == 2*s["products"] + inner + outer + basis


def prepare(n, seed):
    plan, text, stats, blocks = st.specification(n, "strip", seed)
    assert not blocks and set(stats) == set(plan["methods"]) == set(LABELS)
    assert plan["order"] == st.ct.rd.orders(LABELS, seed, 1)
    assert set(text) == {label+".metal" for label in LABELS}
    sizes = allocation(plan, n)
    for label in LABELS:
        arithmetic(n, label, stats[label], plan["methods"][label], sizes, text[label+".metal"])
    return plan, {p: cq.cb.prior.digest(src) for p, src in text.items()}, stats, sizes


def verify(d, n, seed, prepared=None):
    assert (d["n"], d["seed"], d["cohort"]) == (n, seed, "strip")
    assert d["sources"] == st.pins()
    base, shaders, stats, sizes = prepared or prepare(n, seed)
    plan = dict(base, order=st.ct.rd.orders(LABELS, seed, 1))
    assert d["shaders"] == shaders and d["stats"] == stats
    assert d["plan_sha256"] == cq.cb.prior.digest(json.dumps(plan, sort_keys=True))
    with patch.object(cq.cb, "LABELS", LABELS):
        cq.cb.paired_order(d, plan, seed)
    hardware(d, sizes, n)
    cq.outcomes(d, n)
    inputs = {name: sha256() for name in "ab"}
    for name, panel in st.ct.panels(n, seed, n == 1280):
        inputs[name].update(panel)
    assert d["inputs"] == {name: h.hexdigest() for name, h in inputs.items()}
    full_layouts(d)


def audit(root, partial=False):
    # Reuse the full audit's cohort completeness, device consistency,
    # distinct-input, family, order and three-input statistics checks.
    with patch.multiple(cq, expected_files=expected_files, prepare=prepare, verify=verify):
        return cq.audit(root, partial)


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--directory", type=Path, default=ROOT)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--partial", action="store_true")
    mode.add_argument("--check-summary", action="store_true")
    args = ap.parse_args()
    rows = audit(args.directory, args.partial)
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
