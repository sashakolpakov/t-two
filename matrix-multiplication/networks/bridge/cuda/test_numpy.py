"""Run CUDA's actual launch planner with host arrays and a NumPy SGEMM substitute."""
import argparse
from collections import defaultdict
import csv
import ctypes
import json
from pathlib import Path
from runpy import run_path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import audit
import measure
import schedule as s
import numpy as np


class Array(np.ndarray):
    @property
    def data(self):
        return SimpleNamespace(ptr=self.ctypes.data)


class Simulator:
    """Resolve every emitted pointer against a known matrix before multiplying."""
    uint64 = np.uint64
    matmul = staticmethod(np.matmul)

    def __init__(self, p, a, b, c):
        self.cuda = SimpleNamespace(device=SimpleNamespace(get_cublas_handle=lambda: 1), cublas=self)
        self.tables = {}
        self.tiles = {}
        self.calls = []
        self.p = p
        if p["method"] == "direct":
            self.register(a, b, c)

    def asarray(self, data, dtype):
        x = np.asarray(data, dtype).view(Array)
        if x.dtype == np.uint64:
            self.tables[x.ctypes.data] = x
        return x

    def register(self, *arrays):
        for x in arrays:
            for tile in x.reshape(-1, *x.shape[-2:]):
                self.tiles[tile.ctypes.data] = tile

    def sgemmBatched(self, handle, ta, tb, m, n, k, alpha, right, ldb, left, lda,
                     beta, out, ldc, batch):
        assert handle == 1 and ta == tb == 0 and m == n == k == lda == ldb == ldc
        assert ctypes.c_float.from_address(alpha).value == 1
        add = ctypes.c_float.from_address(beta).value
        assert add in (0, 1)
        self.calls.append((batch, int(add)))
        a, b, c = (self.tables[address] for address in (left, right, out))
        assert len(a) == len(b) == len(c) == len(set(c)) == batch
        for l, r, o in zip(a, b, c, strict=True):
            x, y, z = (self.tiles[int(ptr)] for ptr in (l, r, o))
            assert x.shape == y.shape == z.shape == (k, k)
            if add:
                z += x @ y
            else:
                np.matmul(x, y, out=z)

    def get_function(self, name):
        def launch(grid, block, args):
            assert block == (256,) and grid[0]*256 == int(args[-1])**2
            getattr(self, name)(grid[1], *args)
        return launch

    def prepare(self, count, a, b, x, y, sources, k):
        assert count == len(x) == len(y) == len(sources)
        self.register(x, y)
        for m, (raw, target) in enumerate(((a, x), (b, y))):
            blocks = raw[sources[:, m]]
            pieces = [blocks[:, i:i+k, j:j+k] for i in (0, k) for j in (0, k)]
            target[:] = np.stack(s.encode(*pieces)[m], axis=1)

    def recover(self, count, z, c, extra, k):
        assert count == len(c) == len(extra)
        for i, other in enumerate(extra):
            quadrants = s.decode(*z[i])
            if other >= 0:
                quadrants = tuple(x+y for x, y in zip(quadrants, s.decode(*z[other]), strict=True))
            for q, block in enumerate(quadrants):
                u, v = divmod(q, 2)
                c[i, u*k:u*k+k, v*k:v*k+k] = block


def simulate(p, a, b, c):
    host = Simulator(p, a, b, c)
    scratch = np.full(s.counts(p)["workspace_bytes"]//4, np.nan, dtype="f4").view(Array)
    if p["method"] != "direct":
        k = p["half"]
        z = scratch[-p["z_slots"]*7*k*k:].reshape(-1, 7, k, k)
        host.register(z)
    fake = {"cupy": host, "cupy.cuda": host.cuda}
    with patch.dict(sys.modules, fake):
        run = measure.bind(host, np, host, p, a, b, c, scratch)
        c.fill(np.nan)
        run()
    if len(p["passes"]) == 2:
        gates = p["gates"]
        assert host.calls == [(48*gates, 0), (16*gates, int(p["method"] != "independent"))]
    else:
        assert host.calls == ([] if p["method"] == "direct" else [(7, 0)])
    assert np.isfinite(c).all() and np.isfinite(scratch).all()


def full_reference(q, w, seed, a, b):
    left, right, dest, _ = s.geometry(q, seed)
    def expand(edges, tiles):
        dense = np.zeros((q*w, q*w), dtype="f8")
        for (i, j), tile in zip(edges, tiles, strict=True):
            dense[i*w:(i+1)*w, j*w:(j+1)*w] = tile
        return dense
    full = expand(left, a) @ expand(right, b)
    return np.stack([full[i*w:(i+1)*w, j*w:(j+1)*w] for i, j in dest])


def check_maps():
    # Verify signed gate order, signs and destinations independently of the code generator.
    forms = run_path(str(s.HERE.parents[1]/"structured_cubes.py"))["STRASSEN"]
    for i, e in enumerate(np.eye(4, dtype="i4")):
        x, y = s.encode(*e)
        assert x == tuple(left[i] for left, _, _ in forms)
        assert y == tuple(right[i] for _, right, _ in forms)
    for i, e in enumerate(np.eye(7, dtype="i4")):
        assert s.decode(*e) == forms[i][2]


def check():
    assert __debug__
    check_maps()
    # Compare the entire trial order, product identities and operation counts.
    for q, w, seed, pair in s.trials(s.DENSE, s.CYCLE + (2048, 4096)):
        plans = {m: s.plan(q, w, seed, m) for m in pair}
        audit.check_counts(q, w, plans)
        order = s.orders(seed, pair)
        assert len(order) == 8 and sum(r[0] == pair[0] for r in order) == 4
        assert all(a == b[::-1] for a, b in zip(order[::2], order[1::2]))
        _, _, dest, groups = s.geometry(q, seed)
        for p in plans.values():
            for step, group in zip(p["passes"], groups, strict=True):
                for (l, r, o), path in zip(step["slots"], group, strict=True):
                    target = o if o < len(dest) else p["second"].index(o)
                    assert (p["sources"][l][0], p["sources"][r][1], target) == path
    for q in (1, 16):
        for seed in s.SEEDS:
            for w in (32, 64):
                for integer in (True, False):
                    stream = s.inputs(np, q, w, seed)
                    a, b = [(np.rint(x) if integer else x).view(Array) for x in stream]
                    ref = full_reference(q, w, seed, a, b)
                    c = np.empty(ref.shape, dtype="f4").view(Array)
                    for method in ("direct", "independent", "shared"):
                        simulate(s.plan(q, w, seed, method), a, b, c)
                        if integer:
                            np.testing.assert_array_equal(c, ref)
                        else:
                            assert np.linalg.norm(c-ref)/np.linalg.norm(ref) < s.LIMIT
    print("Verified signed maps, paths, raw pointer batches and all NumPy products.")


def check_metal(path):
    """Cross-check the CPU planner and summary schema against a recorded M5 session."""
    data = json.loads(path.read_bytes())
    assert data["device"] == "Apple M5"
    groups = defaultdict(list)
    seen = set()
    specs = s.trials(data["dense"], data["cycle"])
    for row, (q, w, seed, pair) in zip(data["cases"], specs, strict=True):
        assert (row["q"], row["width"], row["seed"], row["control"], row["candidate"]) == (
            q, w, seed, *pair)
        assert row["order"] == s.orders(seed, pair)
        assert row["counts"] == {m: s.counts(s.plan(q, w, seed, m)) for m in pair}
        key = q, w, seed
        if key not in seen:
            hashes = dict(zip("ab", map(s.digest, s.inputs(np, *key)), strict=True))
            assert row["inputs"] == hashes
            seen.add(key)
        groups[q, w, *pair].append(row)
    name = "summary-wide.csv" if path.name == "m5-wide.json" else "summary.csv"
    with path.with_name(name).open(newline="") as f:
        for key, record in zip(sorted(groups), csv.DictReader(f), strict=True):
            rebuilt = audit.summarize(key, groups[key])
            assert record == {k: str(v) for k, v in rebuilt.items()}
    print(f"Matched {len(seen)} input pairs and {len(groups)} summary rows from {path}.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metal", type=Path, nargs="+", default=[], help="also check local M5 files")
    check()
    for source in parser.parse_args().metal:
        check_metal(source)
