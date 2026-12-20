"""Verify disjoint 2x2 matrix products in the third tensor power of LITA-32.

Only the one-level archive and small symbolic identities are materialized.
Run retained.py separately for the one-level matrix multiplication certificate.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import permutations, product
from math import log, prod
from pathlib import Path
from urllib.request import urlopen

import numpy as np

import lita_orbits as lita


COLORS = (0, 1, 2)
CHOICES = tuple(permutations(COLORS))


def graph(archive):
    """Edge colors U,V,W mean proportional left, right and output vectors."""
    edges = [dict() for _ in range(lita.RANK)]
    for color, name in enumerate("uvw"):
        axis = lita.read_axis(archive, name)
        ptr, _, num, den = axis
        groups = defaultdict(list)
        for i, line in enumerate(lita.projective_classes(axis)[1]):
            groups[line].append(i)
        signs = Counter()
        for group in groups.values():
            if len(group) == 1:
                continue
            i, j = group  # larger classes are excluded
            # Projective equality was checked on all entries. Recover the
            # ratio from one coordinate using Python integer cross-products.
            a = int(num[ptr[i]]) * int(den[ptr[j]])
            b = int(num[ptr[j]]) * int(den[ptr[i]])
            if abs(a) != abs(b) or j in edges[i]:
                raise ArithmeticError("expected one signed-unit edge per pair")
            signs[b // a] += 1
            edges[i][j] = edges[j][i] = color
        if signs != {-1: 478, 1: 239}:
            raise ArithmeticError(f"unexpected ratios on {name}: {signs}")
    return edges


def count_paths(edges):
    """Every nontrivial component must be a path with three distinct colors."""
    unused = set(range(len(edges)))
    isolated = 0
    counts = Counter()
    for start, neighbors in enumerate(edges):
        if start not in unused or len(neighbors) > 1:
            continue
        unused.remove(start)
        if not neighbors:
            isolated += 1
            continue
        prev, here = None, start
        colors = []
        while True:
            nxt = [v for v in edges[here] if v != prev]
            if not nxt:
                break
            v, = nxt
            unused.remove(v)
            colors.append(edges[here][v])
            prev, here = here, v
        if sorted(colors) != list(COLORS):
            raise ArithmeticError(f"unexpected path colors {colors}")
        counts[colors[1]] += 1
    if unused or isolated != 11312 or counts != {0: 239, 1: 239, 2: 239}:
        raise ArithmeticError("unexpected graph components")
    print("isolated terms", isolated, "paths by middle color", dict(counts))
    return counts


def cube(middles, assignment):
    """Return the eight term labels in a 4x4x4 box of three paths."""
    pairs = []
    for middle, selected in zip(middles, assignment, strict=True):
        first, last = sorted(set(COLORS) - {middle})
        i = (first, middle, last).index(selected)
        pairs.append((i, i+1))
    return set(product(*pairs))


def packing(middles):
    """Exhaust all 64 choices of subsets. Keep one maximum disjoint packing."""
    cubes = [cube(middles, p) for p in CHOICES]
    best = []
    for mask in range(1 << len(cubes)):
        chosen = [i for i in range(len(cubes)) if mask & (1 << i)]
        if len(chosen) <= len(best):
            continue
        if len(set().union(*(cubes[i] for i in chosen))) == 8*len(chosen):
            best = chosen
    return [CHOICES[i] for i in best]


def check_witnesses():
    """Check the representative packings and conflict pairs in the proof."""
    rows = {"000": ["012", "120", "201"],
            "001": ["012", "021", "210"],
            "012": ["021", "102", "120", "201", "210"]}
    for mid, assignments in rows.items():
        cubes = {"".join(map(str, p)): cube(tuple(map(int, mid)), p)
                 for p in CHOICES}
        if len(set().union(*(cubes[p] for p in assignments))) != 8*len(assignments):
            raise ArithmeticError(f"overlap in {mid} witness")
        conflicts = ([("012", p) for p in assignments] if mid == "012" else
                     [("012", "102"), ("021", "120"), ("201", "210")])
        if any(cubes[p].isdisjoint(cubes[q]) for p, q in conflicts):
            raise ArithmeticError(f"missing conflict in {mid} witness")


def strassen(x, y):
    """Four outputs in row-major order, with exactly seven bilinear gates."""
    a, b, c, d = x
    e, f, g, h = y
    p1 = (a+d)*(e+h)
    p2 = (c+d)*e
    p3 = a*(f-h)
    p4 = d*(g-e)
    p5 = (a+b)*h
    p6 = (c-a)*(e+f)
    p7 = (b-d)*(g+h)
    return p1+p4-p5+p7, p3+p5, p2+p4, p1-p2+p3+p6


def check_substitution():
    # Index all 4x4 pairs of input basis elements simultaneously. Each of
    # the four outputs then gives 16 coefficients of a bilinear polynomial.
    units = np.eye(4, dtype=np.int64)
    x, y = units[:, :, None], units[:, None, :]
    for su, sv, sw in product((-1, 1), repeat=3):
        # alpha changes the U-shared pair, beta the V-shared pair and
        # gamma the W-shared pair. A ratio goes to the following slot.
        expected = np.zeros((4, 4, 4), dtype=np.int64)
        for a, b, c in product(range(2), repeat=3):
            expected[2*b+a, 2*b+c, 2*c+a] += su**a * sv**b * sw**c
        left = [sw**c * x[2*b+c] for b, c in product(range(2), repeat=2)]
        right = [su**a * y[2*c+a] for c, a in product(range(2), repeat=2)]
        actual = np.stack(strassen(left, right))
        actual[2:] *= sv
        if not np.array_equal(actual, expected):
            raise ArithmeticError("signed Strassen substitution failed")
    print("all 64 ordered coefficients agree for each of 8 sign triples")


def verify(data):
    if sha256(data).hexdigest() != lita.DIGEST:
        raise ValueError("pinned LITA32 archive hash mismatch")
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        paths = count_paths(graph(archive))
    check_substitution()
    check_witnesses()
    hist = Counter()
    saved = 0
    for middles in product(COLORS, repeat=3):
        selected = packing(middles)
        count = len(selected)
        if count != (5 if len(set(middles)) == 3 else 3):
            raise ArithmeticError(f"packing size changed for {middles}")
        hist[count] += 1
        saved += count * prod(paths[c] for c in middles)
    r = lita.RANK**3
    if saved != 1269628467 or r-saved != 2849937003533:
        raise ArithmeticError("unexpected rank count")
    print("middle-color triples by maximum packing size", dict(hist))
    print("one fixed assignment saves", sum(paths.values())**3)
    print(f"order {32**3}, independent {r}, saved {saved} ({100*saved/r:.8f}%)")
    print(f"bilinear products at most {r-saved}")
    print(f"recursive exponents {log(r, 32**3):.11f} and {log(r-saved, 32**3):.11f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="local copy of the pinned LITA32 .npz")
    args = parser.parse_args()
    if args.archive:
        verify(args.archive.read_bytes())
    else:
        with urlopen(lita.URL, timeout=30) as response:
            verify(response.read())
