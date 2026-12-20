"""Exact obstruction to componentwise rank reductions in the LITA-32 square.

Usage: python3 -B path_obstruction.py [pinned_lita32.npz]
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import combinations, product
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from lita_orbits import (URL, DIGEST, RANK, DIM, PRIME, modular_coefficients,
                         projective_classes, read_axis)


def components(axes):
    """Classify the equal-factor graph over Q. Colors index the three slots."""
    nbr = np.full((RANK, 3), -1, dtype=np.int64)
    for j, axis in enumerate(axes):
        _, label = projective_classes(axis)
        by_line = defaultdict(list)
        for i, line in enumerate(label):
            by_line[line].append(i)
        for ids in by_line.values():
            if len(ids) == 2:
                nbr[ids, j] = ids[::-1]
            elif len(ids) > 2:
                raise ValueError("unexpected multiplicity")

    degree = (nbr >= 0).sum(axis=1)
    single = np.flatnonzero(degree == 0)
    paths, centers, seen = [], Counter(), set(single)
    for start in np.flatnonzero(degree == 1):
        if start in seen:
            continue
        path, colors = [start], []
        for _ in range(3):
            options = [(c, i) for c, i in enumerate(nbr[path[-1]])
                       if i >= 0 and i not in path]
            if len(options) != 1:
                raise ValueError("expected a path")
            color, nxt = options[0]
            colors.append(color)
            path.append(nxt)
        if (sorted(colors) != [0, 1, 2] or degree[path].tolist() != [1, 2, 2, 1]
                or seen.intersection(path)):
            raise ValueError("unexpected path")
        centers[colors[1]] += 1
        paths.append(path)
        seen.update(path)
    if (len(seen) != RANK or len(single) != 11312
            or centers != {0: 239, 1: 239, 2: 239}):
        raise ValueError("unexpected component census")
    print("isolated terms", len(single), "paths by middle color", dict(centers))
    return single, np.asarray(paths), nbr


def independent(rows):
    """Row rank test in the fixed prime field."""
    a = rows.copy()
    r = 0
    for j in range(a.shape[1]):
        ids = np.flatnonzero(a[r:, j])
        if not len(ids):
            continue
        t = r + ids[0]
        a[[r, t]] = a[[t, r]]
        a[r] = a[r] * pow(int(a[r, j]), -1, PRIME) % PRIME
        a[r+1:] = (a[r+1:] - a[r+1:, j, None]*a[r]) % PRIME
        r += 1
        if r == len(a):
            return True
    return False


def check_spans(axis, k, single, paths, nbr, rng):
    """A nonzero projected minor mod PRIME certifies rank over Q and C.

    Each path has three different lines per color. For each pair of
    components test independence of the union of their bases. Pairs of
    isolated terms already have distinct lines by the graph construction.
    """
    ptr, idx, _, _ = axis
    coeff = modular_coefficients(axis)
    projection = rng.integers(PRIME, size=(DIM, 9), dtype=np.int64)
    # Each CSR row has <=1024 entries. Reducing after the sum fits int64.
    rows = np.column_stack([
        np.add.reduceat(coeff*projection[idx, j], ptr[:-1]) % PRIME
        for j in range(9)])
    basis = np.asarray([[i for i in path if nbr[i, k] < i] for path in paths])
    triples = rows[basis]
    if triples.shape != (717, 3, 9) or not all(map(independent, triples)):
        raise ArithmeticError("failed to certify dimensions within paths")

    # Laplace expansion in the first three rows, using the first d columns.
    # An inconclusive leading minor triggers elimination on all nine columns.
    for d in (4, 6):
        cols = list(combinations(range(d), 3))
        minors = np.column_stack([
            ((np.cross(triples[:, 0, c], triples[:, 1, c]) % PRIME)
             * triples[:, 2, c]).sum(axis=1) % PRIME for c in cols])
        signs = np.asarray([(-1)**(sum(c)-3) for c in cols])
        # Lexicographic complements occur in reverse order. Products and
        # sums of <=20 reduced residues fit signed int64 throughout.
        tail = rows[single, :d] if d == 4 else minors
        det = (minors*signs) @ tail[:, ::-1].T % PRIME
        maybe = det == 0
        if d == 6:
            maybe = np.triu(maybe, 1)
        for i, j in zip(*np.where(maybe)):
            other = rows[single[j]][None] if d == 4 else triples[j]
            if not independent(np.vstack([triples[i], other])):
                raise ArithmeticError(f"inconclusive span certificate {k} {d} {i} {j}")
        pairs = len(paths)*len(single) if d == 4 else len(paths)*(len(paths)-1)//2
        print("slot", k, "joint dimension", d, "pairs", pairs,
              "checked with extra columns", int(maybe.sum()))


def path(center):
    # The two endpoints may be interchanged by reversing the path.
    t = [(0, 0, 0), (0, 1, 1), (1, 1, 2), (2, 2, 2)]
    return [tuple(row[(i-center+1) % 3] for i in range(3)) for row in t]


def support(centers):
    return [tuple(sum(3**level * row[i] for level, row in enumerate(rows)) for i in range(3))
            for rows in product(*(path(c) for c in centers))]


def peel(centers):
    """Lower bound by substitution, valid for arbitrary nonzero coefficients."""
    remaining = support(centers)
    steps = []
    while remaining:
        options = []
        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                counts = Counter(row[j] for row in remaining)
                for y in {row[i] for row in remaining}:
                    terms = [row for row in remaining if row[i] == y]
                    if (len({row[3-i-j] for row in terms}) == len(terms)
                            and all(counts[row[j]] == 1 for row in terms)):
                        options.append((len(terms), i, j, y, terms))
        if not options:
            raise ArithmeticError("no valid substitution")
        d, i, j, y, terms = max(options)
        for row in terms:
            remaining.remove(row)
        steps.append((i, j, y, d))
    rank = sum(step[-1] for step in steps)
    if rank != 4**len(centers):
        raise ArithmeticError("incomplete peeling")
    print("middle colors", centers, "rank", rank,
          "steps (fixed slot, quotient slot, fixed index, terms)", steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?")
    args = parser.parse_args()
    if args.archive:
        data = args.archive.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            data = response.read()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("pinned LITA archive mismatch")
    with np.load(BytesIO(data), allow_pickle=False) as source:
        axes = [read_axis(source, k) for k in "uvw"]
    single, paths, nbr = components(axes)
    rng = np.random.default_rng(3746)
    for k, axis in enumerate(axes):
        check_spans(axis, k, single, paths, nbr, rng)
    for centers in ((1,), (1, 1), (1, 0)):
        peel(centers)


if __name__ == "__main__":
    main()
