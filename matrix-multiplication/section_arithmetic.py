"""Real scalar arithmetic for the weighted 23- and 24-row tensor maps.

Each slot has an explicit addition tree. Count only projected sums on
assignments with a live extension. No dense nine-dimensional array is built.
"""
from collections import Counter
from fractions import Fraction
from functools import cache, reduce
from itertools import combinations
from operator import and_

from centered import bits
from projected_grid import cost as projected
from weighted_sections import (ROWS, SLOTS, check_support, kernels, masks,
                               patterns, rank_bound)


@cache
def tree(p, slot):
    """Group rows first by a common omission, then by common pairs."""
    if p not in (23, 24):
        raise ValueError("expected a weighted 23- or 24-row support")
    col = [row[slot] for row in ROWS[p]]

    def build(ids):
        if len(ids) == 1:
            return ids[0]
        common = reduce(and_, (col[i] for i in ids))
        keys = bits(511 ^ common)
        keys.sort(key=lambda j: (sum(col[i] >> j & 1 for i in ids), j), reverse=True)
        hit = next(h for k in range(1, len(keys)+1) for h in combinations(keys, k)
                   if all(any(col[i] >> j & 1 for j in h) for i in ids))
        groups = {j: [] for j in hit}
        for i in ids:
            groups[next(j for j in hit if col[i] >> j & 1)].append(i)
        return tuple(build(group) for group in groups.values())

    return build(range(p))


def joins(p, slot):
    result = []

    def visit(node):
        if isinstance(node, int):
            return 1 << node, ROWS[p][node][slot]
        children, omissions = zip(*(visit(v) for v in node))
        omit = reduce(and_, omissions)
        union = reduce(int.__or__, children)
        if union != sum(children) or len(children) < 2:
            raise ArithmeticError("invalid join")
        result.append((children, omit))
        return union, omit

    if visit(tree(p, slot)) != ((1 << p)-1, 0):
        raise ArithmeticError("missing leaves or incomplete aggregate")
    return result


@cache
def polynomials(p):
    """Ascending powers of t-1 for the three trees and the odd grid scales."""
    check_support(p)
    hist = [Counter() for _ in SLOTS]
    for ds, _ in patterns(ROWS[p]):
        union = ds[0] | ds[1] | ds[2]
        for s in SLOTS:
            hist[s][ds[s], union] += 1
    freq = [[0]*10 for _ in range(4)]
    for s in SLOTS:
        plan = joins(p, s)
        for (ds, union), count in hist[s].items():
            e = 9-union.bit_count()
            if s == 0 and ds:
                freq[3][e] += count
            live = sum(1 << i for i, row in enumerate(ROWS[p]) if not ds & ~row[s])
            for children, omit in plan:
                if union & omit:
                    continue
                adds = sum(bool(live & child) for child in children)-1
                if adds > 0:
                    freq[s][e-omit.bit_count()] += count*adds
    if any(poly[-1] != 3 for poly in freq[:3]):
        raise ArithmeticError("different leading tree charge")
    return tuple(map(tuple, freq))


@cache
def cost(p, t):
    """R point products, left and right encodings and transposed output."""
    if t < 2:
        raise ValueError("a nonexceptional point is required")
    if p in (12, 14):
        return projected(p, t)
    r = rank_bound(p, t)
    left, right, test, weighted = (
        sum(c*(t-1)**i for i, c in enumerate(poly)) for poly in polynomials(p))
    # Normalize the dual by its common pairing scalar before use. For
    # odd lengths charge at most one nonunit operation per active fibre.
    stem = p*((t+1)**6-t**6)*(t-1+t % 2)
    return (r, left+stem, right+stem,
            test+stem+r-p*t**6+(t % 2)*weighted)


def verify_local(t):
    """Check exact gate counts for the normalized one-axis maps."""
    _, scale, bank = kernels(t, unit=t % 2 == 0)
    for (r, h, slot), op in bank.items():
        rows = [[Fraction(x, scale if slot == h else 1) for x in row] for row in op]
        if sum(max(sum(bool(x) for x in row)-1, 0) for row in rows) != t-1:
            raise ArithmeticError("wrong number of sums in a fibre")
        scales = 0
        for row in rows:
            # A common coefficient on the entire row scales its sum once.
            support = [abs(x) for x in row if x]
            if len(set(support)) == 1:
                scales += support[0] != 1
            else:
                scales += sum(x != 1 for x in support)
        if scales > t % 2:
            raise ArithmeticError("too many nonunit scalings")


def projection_check(p):
    """Independent t=2 check by literal projected addresses, one join at a time.

    For each retained point, index every child by the coordinates of its
    parent. Deduplicate these indices before charging a multiway sum.
    """
    shadows = masks(ROWS[p])
    lookup = [{d: sum(1 << i for i in ids) for d, ids in col.items()} for col in shadows]
    points = []
    odd = 0
    for address in range(4**9):
        ds = [0, 0, 0, 0]
        for j in range(9):
            ds[(address >> (2*j)) & 3] |= 1 << j
        if all(ds[s] in lookup[s] for s in SLOTS):
            points.append(address)
            odd += bool(ds[0])
    if len(points) != rank_bound(p, 2) or odd != sum(polynomials(p)[3]):
        raise ArithmeticError("wrong live region")
    for s in SLOTS:
        total = 0
        for children, omit in joins(p, s):
            # Two bits per label. One byte suffices for a child set.
            if len(children) > 8:
                raise ArithmeticError("more than eight children")
            keep = sum(3 << (2*j) for j in bits(511 ^ omit))
            seen = bytearray(4**9)
            for address in points:
                d = sum(1 << j for j in range(9) if (address >> (2*j)) & 3 == s)
                live = lookup[s][d]
                seen[address & keep] |= sum(1 << k for k, x in enumerate(children)
                                            if x & live)
            total += sum(mask.bit_count()-1 for mask in seen if mask)
        if total != sum(polynomials(p)[s]):
            raise ArithmeticError("projected additions differ")


if __name__ == "__main__":
    for t in range(2, 25):
        verify_local(t)
    for p in (23, 24):
        projection_check(p)
        print("verified", p, polynomials(p))
        for t in (8, 9, 10, 14, 16):
            print(p, t, cost(p, t))
