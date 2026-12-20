"""Certify a product-count obstruction for the paired six-axis construction.

Supply the stdout of six_supports.c on stdin. Only standard Python is used.
"""
from collections import Counter
from itertools import combinations, product
import sys

from order_cover import BASES, blocks
from paired_six import ALL, LABELS, ROWS, SLOTS, rank_bound

EXPECTED = {
    # (number of disjoint extras, possible faces, best jointly allowed
    # single-coordinate faces, best two-coordinate faces) -> supports.
    (2, 0, 0, 0): 448,
    (2, 1, 1, 0): 192,
    (2, 3, 0, 2): 64,
    (2, 6, 0, 4): 32,
    (4, 0, 0, 0): 192,
    (8, 0, 0, 0): 32,
    (8, 3, 0, 2): 128,
}


def profile(rows, count):
    """Bound structural zeros, relaxing compatibility between paired rows."""
    if (rows[0] != ROWS[0] or any(len(set(c)) != 8 for c in zip(*rows)) or
            any(a | b | c != ALL or any(x.bit_count() != 2 for x in (a,b,c))
                for a,b,c in rows)):
        raise ArithmeticError("malformed support")
    required, exclusions = set(), set()
    disjoint = 0
    for idx in product(range(8), repeat=3):
        a, b, c = (rows[r][s] for s, r in enumerate(idx))
        repeated = (a & b) | (b & c) | (a & c)
        triple = a & b & c
        if triple:
            if repeated == triple:
                required.add(triple)
            continue
        if not repeated:
            disjoint += 1
            continue
        # All members of one such clause cannot be uncentered at once.
        alone = frozenset((idx[s], s, j)
                          for s, mask in enumerate((b & c, c & a, a & b))
                          for j in LABELS if mask >> j & 1)
        exclusions.add(alone)
    if disjoint != count+8 or not all(1 << j in required for j in LABELS):
        raise ArithmeticError("wrong number of disjoint terms or missing correction")
    forced = {next(iter(c)) for c in exclusions if len(c) == 1}

    # Test all slots in the main grid and in all six singleton corrections.
    # A face is removable if every participating leaf vanishes on it.
    faces = []
    for mask in [0] + [1 << j for j in LABELS]:
        for s in SLOTS:
            options = [[(r, s, j) for j in LABELS
                        if not row[s] >> j & 1 and (r, s, j) not in forced]
                       for r, row in enumerate(rows) if row[s] & mask == mask]
            if not all(options):
                continue
            if not mask or len(options) != 2 or any(len(q) != 1 for q in options):
                raise ArithmeticError("unexpected shape of an admissible face")
            faces.append(frozenset(q[0] for q in options))
    widths = [len({j for _, _, j in face}) for face in faces]
    if len(set(widths)) > 1:
        raise ArithmeticError("mixed codimensions need separate prices")
    for k in range(len(faces), -1, -1):
        for group in combinations(faces, k):
            chosen = frozenset().union(*group)
            if not any(bad <= chosen for bad in exclusions):
                return count, len(faces), k if 1 in widths else 0, k if 2 in widths else 0
    raise ArithmeticError("no feasible empty choice")


def classify(stream):
    histogram, seen = Counter(), set()
    summary = None
    for line in stream:
        if summary is not None:
            raise ValueError("data after completion record")
        if line.startswith("total "):
            _, total, kept = line.split()
            summary = int(total), int(kept)
            continue
        *flat, count = map(int, line.split())
        if len(flat) != 24 or bytes(flat) in seen:
            raise ValueError("bad or duplicate support")
        seen.add(bytes(flat))
        rows = [tuple(flat[i:i+3]) for i in range(0, 24, 3)]
        histogram[profile(rows, count)] += 1
    if summary != (15719584, 1088) or histogram != EXPECTED:
        raise ArithmeticError(f"incomplete enumeration {summary} {histogram}")
    print("normalized supports, passing filters", *summary)
    print("face bounds", dict(sorted(histogram.items())))


def family_floor(t):
    m = t+1
    return m**6 + 6*m**5 - max(m**4, 4*m**3)


def hk(p, n):
    """Hopcroft-Kerr product count for p by 2 by n."""
    return (3*p*n+max(p,n)+1)//2


def two_wide(n):
    # Cyclically rotate the three leftover trace tensors so their
    # dimension of length two always becomes the contraction axis.
    s = n-2
    return blocks(s)+hk(n,n)+hk(n,s)+hk(s,s)


def dominance():
    # Every t in the short range has an explicit cheaper competitor.
    exceptions = []
    for t in range(1, 64):
        n = 2*t*t
        floor = family_floor(t)
        if t >= 3 and floor != rank_bound(t):
            raise ArithmeticError("wrong achieved count")
        if blocks(n) >= floor:
            exceptions.append(t)
            if two_wide(n) >= floor:
                raise ArithmeticError(f"no improvement at t={t}")
    if exceptions != [13]:
        raise ArithmeticError(f"unexpected exceptions {exceptions}")
    if (blocks(336), blocks(338), rank_bound(13), two_wide(338)) != (
            10157280, 10848432, 10718064, 10668848):
        raise ArithmeticError("changed order-338 prices")
    # Cover 127*32**k < n <= 4064*32**k. Use q = ceil(n/32**k)
    # and compare with (q-1)*32**k to pay for all padding.
    if BASES[32] != 14180 or 14180**25 > 32**69:
        raise ArithmeticError("incorrect LITA exponent")
    for q in range(128, 4065):
        if (5*blocks(q))**25 > 6**25*(q-1)**69:
            raise ArithmeticError(f"padded cover failed at {q}")
    if (5*64**5*(64+12))**25 <= 6**25*(2*64**2)**69:
        raise ArithmeticError("tail comparison failed")
    print("all digit sizes covered, square-only exceptions", exceptions)
    print("order 338, paired", rank_bound(13), "two-wide", two_wide(338))


if __name__ == "__main__":
    dominance()
    classify(sys.stdin)
