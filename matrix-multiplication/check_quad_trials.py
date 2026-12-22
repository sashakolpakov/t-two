"""Rebuild the quad trial plans and paired CSV using CPU checks only.

Use --partial to audit completed files while other seeds are outstanding.
The trial archives retain hashes and measured FP64 discrepancies, so this
checks the recorded validation and regenerates the input hashes.
"""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from datetime import datetime
from hashlib import sha256
from io import StringIO
from itertools import combinations
import json
import math
from pathlib import Path
import re
import sys
from unittest.mock import patch

import check_basis_trials as cb
import quad_trials as qt


ROOT = Path(__file__).resolve().parent / "quad-trials"
FAMILIES = dict(standard=("rs2", "rsq"), balanced=("rg2", "rgq"),
                cyclic=("c2", "csq", "ctp", "cp"))
FAMILY = {name: family for family, labels in FAMILIES.items() for name in labels}
LABELS = tuple(FAMILY)
PAIRS = [(b, a) for a, b in combinations(LABELS, 2)]
SQUARE = {"rsq", "rgq", "csq", "ctp"}
BATCHES = [144]*10 + [136]*15 + [120, 120, 130, 140]


def expected_files():
    assert qt.qm.LABELS == LABELS and len(PAIRS) == 28
    assert qt.ORDERS == {1280: cb.OFFSETS[:1], 10240: cb.OFFSETS}
    return {f"quad-{n}-{n+off}.json": (n, n+off)
            for n, offsets in qt.ORDERS.items() for off in offsets}


def hardware(d, plan, n):
    assert d["device"] == "Apple M5" and d["os"] and d["numpy"]
    assert d["threads_per_threadgroup"] == 256 and d["max_threadgroup_memory_bytes"] == 32768
    assert d["metal_fast_math"] is False and d["mps_allow_reduced_precision"] is False
    assert d["pair_positions"] == [(i&17) | ((i&6)<<1) | ((i&8)>>2) for i in range(32)]
    assert d["build"] == qt.ct.rd.vg.BUILD[:-1] + ["native.mm"]
    assert d["driver_sha256"] == cb.prior.digest(qt.dt.dv.driver_source(False))
    assert d["timing"] == "GPU command buffer end minus start time, milliseconds"
    assert d["submit_timing"] == (
        "Monotonic wall milliseconds from command buffer creation through completion")
    sizes = d["buffer_bytes"]
    assert sizes == {k: 4*n*n if type(v) is str else v for k, v in plan["buffers"].items()}
    assert sizes["a"] == sizes["b"] == sizes["out"] == 4*n*n
    block = 4*(n//20)**2
    assert sorted(v for k, v in sizes.items() if k.startswith("tmp")) == [
        block*x for x in (144, 144, 359, 359, 396)]
    total = sum(sizes.values())
    assert total == 2602*block <= min(d["recommended_max_working_set_bytes"], 3000*2**20)
    assert (50 if total > 2**31 else 25) <= d["free_pct_before"] <= 100
    t0, t3 = (datetime.fromisoformat(d[x]).timestamp() for x in ("start", "end"))
    t1, t2 = d["measured_start_unix"], d["measured_end_unix"]
    vm = d["vm_samples"]
    assert vm[0][0] <= t0 < t1 < t2 < t3 <= vm[-1][0]
    assert vm[0][1] == 1 and all(math.isfinite(t) and v in (1, 2, 4) for t, v in vm)
    assert all(a[0] < b[0] for a, b in zip(vm, vm[1:]))
    # The ternary smoke test can be shorter than a sampling interval.
    if n == 10240:
        assert any(t1 <= t <= t2 for t, _ in vm)
    elapsed = sum(map(sum, d["submit_ms"].values()))/1000
    assert -0.001 < t2-t1-elapsed < 1.0


def outcomes(d, n):
    assert d["integer"] is (n == 1280) and d["limit"] == 0.0002
    errors = d["errors"]
    assert set(errors) == set(d["replay_nocache"]) == set(LABELS)
    assert all(type(x) is bool for x in d["replay_nocache"].values())
    assert d["warmup_hashes"] == {k: e["sha256"] for k, e in errors.items()}
    for key, e in errors.items():
        assert e["entries"] == n*n and e["passed"] is True
        assert re.fullmatch("[0-9a-f]{64}", e["sha256"])
        assert 0 <= e["relative_frobenius"] < d["limit"]
        assert math.isfinite(e["max_abs"]) and e["max_abs"] >= 0
        assert (e["relative_frobenius"] == 0) == (e["max_abs"] == 0)
        if n == 1280 and FAMILY[key] != "cyclic":
            assert e["max_abs"] == 0, key


def arithmetic(n, label, s, steps, buffers, code):
    """Compute FP32 prices from tile dimensions and emitted register loops."""
    cyclic = FAMILY[label] == "cyclic"
    k = n//(20 if cyclic else 8)
    rank = dict(standard=7*49, balanced=7*48, cyclic=3990)[FAMILY[label]]
    groups = rank*(k//32)**2
    assert k%32 == 0 and steps
    for step in steps:
        assert step["source"] == label+".metal" and step["threads"] > 0
        assert set(step["buffers"]) <= buffers.keys()
    if label == "cp":
        # Each of 3*d*(d-1) joins removes a transpose add per scalar
        # and one eight-add reconstruction per 2x2 output. Contractions
        # concatenate, so all original multiply-accumulates remain.
        joins = 3*10*9
        assert s["batches"] == BATCHES and s["rank"] == rank
        assert len(steps) == 3+4*len(BATCHES)
        assert [step["name"] for step in steps[:2]] == ["front0", "front1"]
        assert steps[-1]["name"] == "finish"
        assert s["pairs_per_slot"] == joins and s["unique_per_slot"] == rank-joins
        assert s["decoded_tiles"] == 7*(rank-joins) and s["paired_tiles"] == 7*joins
        assert s["saved_bytes"] == 16*joins*k*k
        assert s["map_words"] == (23000-3*joins)*k*k
        assert s["linear"] == (29111-joins)*k*k
        assert sum(s["output_batches"]) == rank-joins
        for j, (count, size) in enumerate(zip(s["output_batches"], BATCHES, strict=True)):
            a, b, mid, adj = steps[2+4*j:6+4*j]
            assert [a["name"], b["name"], adj["name"]] == [f"map0_{j}", f"map1_{j}", f"adj{j}"]
            assert a["threads"] == b["threads"] == adj["threads"] == k*k
            assert mid["threads"] == 32*count*(k//32)**2
            if count == size:
                assert mid["name"] == "leaf" and "params" not in mid
                continue
            assert mid["name"] == "path_leaf" and len(mid["params"]) == count < size
            indices = []
            for word in mid["params"]:
                x, y, u, v = word.to_bytes(4, "little")
                indices.append((x, y))
                if (u, v) != (255, 255):
                    assert x != u and y != v
                    indices.append((u, v))
            assert len(indices) == size and all(set(col) == set(range(count)) for col in zip(*indices))
        h = k//2
        products = 7*rank*h**3
        inner = rank*h*h*(10*(k//32)+8) - 8*joins*h*h
        total = 2*products + inner + (29111-joins)*k*k
        assert s["total"] == total and s["leaf"] == h
        assert s["products"] == products and s["inner_maps"] == inner
        assert s["tiles"] == 7*rank and s["basis_adds"] == 0
        return

    if cyclic:
        batches = BATCHES
        names = ["front0", "front1"]
        for i in range(len(batches)):
            names += [f"map0_{i}", f"map1_{i}", "leaf", f"adj{i}"]
        names.append("finish")
        assert (s["rank"], s["order"], s["live"]) == (rank, 20, 487)
        assert s["batches"] == batches
        assert s["widths"] == [80]*10+[60]*10+[110]*5+[65, 65, 67, 67]
        assert s["forward"] == [8809, 8356, 8356]
        assert s["map_words"] == 23000*k*k
        outer = (sum(s["forward"])+rank-400)*k*k
        assert outer == s["linear"] == 29111*k*k
    else:
        batches = [rank//7]*7
        names = [name for i in range(7) for name in (f"pack_{i}", "leaf", f"scatter_{i}")]
        outer = (1674 if FAMILY[label] == "standard" else 3158)*k*k
        assert s["outer_maps"] == outer
    assert sum(batches) == rank and names == [step["name"] for step in steps]
    leaves = [step for step in steps if step["name"] == "leaf"]
    for step, size in zip(leaves, batches, strict=True):
        assert step["threads"] == 32*size*(k//32)**2
        assert len(set(step["buffers"])) == len(step["buffers"]) == 3
        assert all(type(buffers[b]) is int and buffers[b] >= 4*size*k*k for b in step["buffers"])
    assert all(step["threads"] == k*k//(1 if cyclic else 2)
               for step in steps if step["name"] != "leaf")
    square = label in SQUARE
    two = label == "ctp"
    h = k//(4 if square else 2)
    count = 49 if square else 7
    assert s["leaf"] == h and s["tiles"] == count*rank
    assert s["products"] == s["tiles"]*h**3
    # Each SIMD group produces 16 fragments. A two-pass group carries
    # 21 initial zeros, then reuses partial sums for its next 28 MACs.
    leaf = code.split("kernel void leaf(")[1].split("kernel void ", 1)[0]
    stride = 4 if square else 2
    loop = rf"for \(uint k=0; k<{k//8}; k\+={stride}\) \{{([^}}]*)\}}"
    bodies = re.findall(loop, leaf)
    assert len(bodies) == 1+two
    macs = [body.count("mac(p") for body in bodies]
    assert macs == ([21, 28] if two else [49] if square else [28])
    zeros = leaf.count("=0.0f;")
    assert zeros == macs[0]
    if "init_add" in s or square or not cyclic:
        assert s["init_add"] == zeros*64*groups
    iterations = groups*(k//(stride*8))
    assert sum(macs)*512*iterations == s["products"]
    inside = sum(body.count("float2 w") for body in bodies)
    outside = leaf.count("float2 w")-inside + len(re.findall(r"\bp\d+_\d+\+=", leaf))
    assert (inside, outside) == ((66, 54) if two else (66, 82) if square else (20, 32))
    inner = 64*(inside*iterations + outside*groups)
    basis = 4*(n*n if cyclic else rank*k*k) if square else 0
    assert code.count("simd_shuffle(") == code.count("simd_shuffle_xor(") == basis//(2*k*k)
    assert s.get("basis_adds", 0) == basis and s["inner_maps"] == inner
    if square and cyclic:
        assert s["leaf_read_blocks"] == (2+two)*rank*(k//32)
    assert s["total"] == 2*s["products"] + inner + outer + basis


def prepare(n, seed):
    # The generator uses the seed solely to permute the balanced rows.
    # Retain small hashes and dispatches, releasing the Metal text by order.
    plan, text, stats, blocks = qt.specification(n, "quad", seed)
    assert not blocks and set(stats) == set(plan["methods"]) == set(LABELS)
    assert plan["order"] == qt.ct.rd.orders(LABELS, seed, 1)
    assert set(text) == {label+".metal" for label in LABELS}
    for label in LABELS:
        arithmetic(n, label, stats[label], plan["methods"][label], plan["buffers"],
                   text[label+".metal"])
    return plan, {p: cb.prior.digest(src) for p, src in text.items()}, stats


def verify(d, n, seed, prepared=None):
    assert (d["n"], d["seed"], d["cohort"]) == (n, seed, "quad")
    assert d["sources"] == qt.pins()
    base, shaders, stats = prepared or prepare(n, seed)
    plan = dict(base, order=qt.ct.rd.orders(LABELS, seed, 1))
    assert d["shaders"] == shaders and d["stats"] == stats
    assert d["plan_sha256"] == cb.prior.digest(json.dumps(plan, sort_keys=True))
    with patch.object(cb, "LABELS", LABELS):
        cb.paired_order(d, plan, seed)
    hardware(d, plan, n)
    outcomes(d, n)
    digests = {key: sha256() for key in "ab"}
    for key, panel in qt.ct.panels(n, seed, n == 1280):
        digests[key].update(panel)
    assert d["inputs"] == {key: h.hexdigest() for key, h in digests.items()}


def audit(root, partial=False):
    if not __debug__:
        raise RuntimeError("enable assertions")
    expected = expected_files()
    paths = {path.name: path for path in root.glob("*.json")}
    assert paths and paths.keys() <= expected.keys(), paths.keys() - expected.keys()
    if not partial:
        assert paths.keys() == expected.keys(), expected.keys() - paths.keys()
        assert not list(root.glob("*.partial"))
    groups = defaultdict(list)
    devices = set()
    programs = {}
    for name, (n, seed) in expected.items():
        if name in paths:
            d = json.loads(paths[name].read_bytes())
            if n not in programs:
                programs[n] = prepare(n, seed)
            verify(d, n, seed, programs[n])
            devices.add(cb.machine(d))
            groups[n].append(d)
    assert len(devices) == 1
    rows = []
    for n, ds in groups.items():
        for key in "ab":
            assert len({d["inputs"][key] for d in ds}) == len(ds)
        for key in ("sources", "stats", "shaders", "buffer_bytes"):
            assert all(d[key] == ds[0][key] for d in ds)
        for a, b in PAIRS:
            row = cb.summarize(ds, a, b)
            row.update(distribution="ternary" if n == 1280 else "gaussian",
                       candidate_family=FAMILY[a], reference_family=FAMILY[b])
            rows.append(row)
    return rows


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
