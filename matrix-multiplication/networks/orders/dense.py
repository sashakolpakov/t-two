"""Paired GPU comparisons for full dense products and the ten-block masks."""
from collections import defaultdict
import csv
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median


_NAMES = {
    "d2": "D2", "hs2": "HS2", "fused": "Fused D2",
    "structured": "Signed circuit", "masked_classical": "Admissible paths",
    "dense_strassen": "One-level Strassen", "tetrahedron": "Tetrahedron",
    "bilr": "BILR", "cublas": "cuBLAS", "mps": "MPS",
    "hs2-lt": "HS2 Lt", "d2-serial": "Original D2",
}


def _table(net, source):
    with (net/source).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _row(device, n, product, candidate, control, session, source, *,
         pct, rounds, wins, candidate_ms, control_ms):
    n, rounds, wins = int(n), int(rounds), int(wins)
    pct, candidate_ms, control_ms = map(float, (pct, candidate_ms, control_ms))
    assert device in ("M5", "A6000") and n > 0
    assert product in ("GG", "TG", "TU", "TT")
    assert 0 <= wins <= rounds and rounds > 0 and rounds % 2 == 0
    assert isfinite(pct) and pct < 100 and 0 < candidate_ms < float("inf")
    assert 0 < control_ms < float("inf") and candidate != control
    return dict(family="Dense" if product == "GG" else "Masks", device=device,
                n=n, product=product, candidate=candidate, control=control,
                session=session, pct=pct, rounds=rounds, wins=wins,
                candidate_ms=candidate_ms, control_ms=control_ms, source=source)


def _summary(record):
    return dict(pct=record["gpu_saved_pct"], wins=record["gpu_wins"],
                rounds=record["rounds"], candidate_ms=record["gpu_candidate_ms"],
                control_ms=record["gpu_control_ms"])


def _paired(samples, candidate, control):
    """Pool the round ratios, never divide the two marginal medians."""
    x, y = [], []
    for times in samples:
        assert len(times[candidate]) == len(times[control]) > 0
        x.extend(times[candidate])
        y.extend(times[control])
    assert all(isfinite(t) and t > 0 for t in x + y)
    saves = [100*(1-a/b) for a, b in zip(x, y, strict=True)]
    return dict(pct=median(saves), rounds=len(saves), wins=sum(v > 0 for v in saves),
                candidate_ms=median(x), control_ms=median(y))


def _cuda_pair(net, source, n, method="d2", control="hs2"):
    data = json.loads((net/source).read_text())
    assert data["n"] == n and data["tf32"] is False
    assert data["device"] == "NVIDIA RTX A6000"
    cases = data["cases"]
    assert [c["seed"] for c in cases] == [20261222, 20261223]
    for case in cases:
        assert case["errors"] == case["replay"]
        assert all(0 <= e["relative"] < 2e-4 for e in case["errors"].values())
        order = case["order"]
        assert len(order) == 8
        assert all(set(pair) == {method, control} and len(pair) == 2 for pair in order)
        assert all(a == b[::-1] for a, b in zip(order[::2], order[1::2]))
        assert len(case["gpu_ms"][method]) == len(order)
    return _paired([c["gpu_ms"] for c in cases], method, control)


def _sweep(net):
    # Load the repository's own receipt list and permutation checks from net.
    records = run_path(str(net/"cuda_crossover.py"))["records"]()
    groups = defaultdict(list)
    for rec in records:
        groups[rec["sample"], rec["card"], rec["n"]].append(rec)
    for (sample, card, n), group in groups.items():
        assert len(set(r["seed"] for r in group)) == len(group)
        # The viewer embeds all three original seeds for each 10,240 card.
        if len(group) > 1:
            assert n == 10240 and len(group) == 3 and sample == "Original"
            source = "cuda-crossover.html"
        else:
            path = group[0]["source"]
            source = path.removeprefix("networks/") if path.startswith("networks/") else "../"+path
        session = f"Three-way {sample.lower()}, card {card}"
        for control in ("hs2", "cublas"):
            stats = _paired([r["samples_ms"] for r in group], "d2", control)
            yield _row("A6000", n, "GG", "D2", _NAMES[control], session, source, **stats)


def supplemental(net):
    """Other whole-product controls from the package and the original CUDA mask trial."""
    masks = {'general': 'TG', 'upper': 'TU', 'tridiagonal': 'TT'}
    source = 'repro/runs/m5-masks/summary.csv'
    for r in _table(net, source):
        if r['seed'] == 'pooled':
            yield _row('M5', 10240, masks[r['mask']], 'Signed circuit', 'HS2',
                       'Package masks', source, pct=r['gpu_saved_pct'], wins=r['gpu_wins'],
                       rounds=r['rounds'], candidate_ms=r['gpu_structured_ms'], control_ms=r['gpu_hs2_ms'])
    for suite in ('masks', 'warmup', 'sweep'):
        source = f'repro/runs/a6000-{suite}/summary.csv'
        for r in _table(net, source):
            assert r['suite'] == suite and r['device'] == 'NVIDIA RTX A6000'
            yield _row('A6000', r['order'], r['product'], _NAMES[r['candidate']], _NAMES[r['control']],
                       f'Package {suite}', source, **_summary(r))
    for name, product in masks.items():
        source = f'hexagon-masks-cuda/10240-{name}-20261222.json'
        trial = json.loads((net/source).read_bytes())
        assert trial['mask'] == name and trial['n'] == 10240 and trial['tf32'] is False
        controls = ('hs2','masked_classical','d2')
        assert len(trial['order']) == 8
        assert all(sorted(r) == sorted(('structured', *controls)) for r in trial['order'])
        for control in controls:
            yield _row('A6000', 10240, product, 'Signed circuit', _NAMES[control],
                       'Four methods', source, **_paired([trial['gpu_ms']], 'structured', control))


def rows(net: Path):
    """Yield one row per comparison and session, using sources relative to networks/."""
    net = net.resolve()
    source = "../confirmation-trials/summary.csv"
    pooled, = [r for r in _table(net, source) if r["seed"] == "pooled"]
    yield _row("M5", 10240, "GG", "D2", "HS2", "Confirmation", source,
               pct=pooled["gpu_saved_pct"], rounds=pooled["rounds"], wins=pooled["gpu_wins"],
               candidate_ms=pooled["gpu_d2_ms"], control_ms=pooled["gpu_hs2_ms"])

    source = "m5-summary.csv"
    metal = [r for r in _table(net, source) if r["workload"] == "order20"]
    assert len(metal) == 3
    for r in metal:
        assert int(r["n"]) == 10240
        yield _row("M5", r["n"], "GG", _NAMES[r["candidate"]], _NAMES[r["control"]],
                   "Three-way", source, **_summary(r))

    for source, session in (("paired-products.csv", "Two-method"),
                            ("repeat-hs2/summary.csv", "Repeat"),
                            ("repro/runs/package.csv", "Package check")):
        for r in _table(net, source):
            label = session
            if source == "paired-products.csv" and r["device"] == "M5" and r["candidate"] == "d2":
                label = "Confirmation replay"
            yield _row(r["device"], r["order"], r["product"], _NAMES[r["candidate"]],
                       _NAMES[r["control"]], label, source, **_summary(r))

    for n in (10240, 11520, 12800, 15360, 17920):
        source = f"crossover/d2-pairs-{n}-a6000.json"
        yield _row("A6000", n, "GG", "D2", "HS2", "Crossover, card 1", source,
                   **_cuda_pair(net, source, n))

    yield from _sweep(net)
    yield from supplemental(net)

    source = "locality/summary.csv"
    for r in _table(net, source):
        n = int(r["order"])
        stats = _cuda_pair(net, "locality/"+r["record"], n, "candidate", "control")
        assert stats["wins"] == int(r["gpu_wins"])
        for key, column in (("pct", "gpu_paired_pct"), ("candidate_ms", "gpu_candidate_ms"),
                            ("control_ms", "gpu_control_ms")):
            assert abs(stats[key]-float(r[column])) < 0.000006
        yield _row("A6000", n, "GG", "Overlapped D2", _NAMES[r["control"]],
                   "Locality", source, **stats)

    source = "leaf_tune/paired.json"
    yield _row("A6000", 10240, "GG", "D2 Lt", "HS2 Lt", "Library kernels", source,
               **_cuda_pair(net, source, 10240))
    for variant, method, name in (("pipeline", "pipeline", "Pipelined D2"),
                                  ("grouped", "grouped", "Grouped D2"),
                                  ("recovery", "grouped", "Grouped D2 with combined recovery")):
        source = f"grouped/{variant}-hs2.json"
        yield _row("A6000", 10240, "GG", name, "HS2", "Scheduling", source,
                   **_cuda_pair(net, source, 10240, method))
