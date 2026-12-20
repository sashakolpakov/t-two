"""One weighted grid for a batch or for a single product with shared blocks.

All arithmetic in the checks is integer. Only the products between linear
forms of the two inputs count in rank_bound. See weighted-sections.md.
"""
from collections import Counter
from functools import cache
from itertools import product
from math import comb, prod
from random import Random

import centered
import shortened
from paired_six import along
from projected_grid import TWELVE, EXPECTED
from sparse_grid import ROWS as FOURTEEN, COEFFICIENTS as SPARSE


# For p=8 only, the rows are the eight terms of classical 2 by 2 blocking.
ROWS = {
    6: centered.parse("""
01 23 45
02 14 35
03 25 14
12 45 03
23 15 04
34 02 15
"""),
    8: centered.parse("""
01 23 45
02 14 35
12 34 05
03 15 24
13 25 04
34 05 12
25 04 13
45 01 23
"""),
    12: TWELVE,
    13: FOURTEEN[1:],
    14: FOURTEEN,
    **centered.SUPPORTS,
}
CODES = (0, 1, 2, 5, 3, 4, 6, 7)
EXTRAS = ((2, 6, 1), (4, 5, 3))
SIGMA = (0, 1, 3, 2, 5, 4)
SLOTS = range(3)


def sign(p, row, slot):
    return -1 if p == 8 and row == 2 and slot < 2 else 1


def axes(p, row, slot):
    if p == 8 and row in EXTRAS[1]:
        r = EXTRAS[0][EXTRAS[1].index(row)]
        return tuple(SIGMA[j] for j in axes(p, r, slot))
    return tuple(j for group in ((1, 2), (2, 0), (1, 0))[slot]
                 for j in centered.bits(ROWS[p][row][group]))


def partners(p, row, j):
    return tuple(s for s in SLOTS if not (ROWS[p][row][s] >> j & 1))


def check_support(p):
    rows = ROWS[p]
    ell = rows[0][0].bit_count()
    full = (1 << (3*ell))-1
    if len(rows) != p or any(len(set(col)) != p for col in zip(*rows)):
        raise ArithmeticError("bad projection")
    for r, (a, b, c) in enumerate(rows):
        if a | b | c != full or any(x.bit_count() != ell for x in (a, b, c)):
            raise ArithmeticError("invalid row")
        for s in SLOTS:
            if set(axes(p, r, s)) != set(centered.bits(full ^ rows[r][s])):
                raise ArithmeticError("invalid axes")
        if sign(p, r, 0)*sign(p, r, 1)*sign(p, r, 2) != 1:
            raise ArithmeticError("wrong diagonal sign")
    extra = [(a, b, c) for a, b, c in product(range(p), repeat=3)
             if not a == b == c and rows[a][0] | rows[b][1] | rows[c][2] == full]
    if extra != (list(EXTRAS) if p == 8 else []):
        raise ArithmeticError(f"unexpected partitions {extra}")
    if p != 8:
        return
    if sorted(CODES) != list(range(8)) or sorted(SIGMA) != list(range(6)):
        raise ArithmeticError("invalid assignment")
    for s, (r, u) in enumerate(zip(*EXTRAS)):
        if CODES[r] ^ CODES[u] != 1 << s:
            raise ArithmeticError("paired blocks differ")
        if tuple(SIGMA[j] for j in axes(p, r, s)) != axes(p, u, s):
            raise ArithmeticError("paired digit order differs")
        if any(partners(p, r, j) != partners(p, u, SIGMA[j]) for j in range(6)):
            raise ArithmeticError("paired maps differ")
    if sum(sign(p, a, 0)*sign(p, b, 1)*sign(p, c, 2) for a, b, c in extra):
        raise ArithmeticError("wrong paired signs")


def masks(rows):
    """For each slot, map every live exceptional set to its eligible rows."""
    shadow = [{}, {}, {}]
    for r, row in enumerate(rows):
        for s, mask in enumerate(row):
            d = mask
            while True:
                shadow[s].setdefault(d, []).append(r)
                if not d:
                    break
                d = (d-1) & mask
    return shadow


def patterns(rows):
    x, y, z = masks(rows)
    for a in x:
        for b in y:
            if not a & b:
                for c in z:
                    if not (a | b) & c:
                        yield (a, b, c), (x[a], y[b], z[c])


@cache
def coefficients(rows):
    length = 3*rows[0][0].bit_count()
    v = [0]*(length+1)
    for (a, b, c), _ in patterns(rows):
        v[length-(a | b | c).bit_count()] += 1
    return tuple(v)


def rank_bound(p, t):
    if t < 1:
        raise ValueError("positive digit lengths required")
    return sum(c*(t-1)**i for i, c in enumerate(coefficients(ROWS[p])))


def unequal(rows, digits):
    """Same disjoint-set formula, one ordinary multiplicity per label."""
    if len(digits) != 3*rows[0][0].bit_count() or min(digits) < 1:
        raise ValueError("incorrect digit lengths")
    return sum(prod(t-1 for j, t in enumerate(digits) if not ((a | b | c) >> j & 1))
               for (a, b, c), _ in patterns(rows))


def compare():
    """Expand the previous charges in the same variable t-1."""
    for p, rows in sorted(ROWS.items()):
        check_support(p)
        new = coefficients(rows)
        print(p, new)
        if (p in SPARSE and new != SPARSE[p]) or (p == 12 and new != EXPECTED[12][0]):
            raise ArithmeticError("two-cover count changed")
        if p not in centered.SUPPORTS:
            continue
        if p in shortened.COEFFICIENTS:
            terms = shortened.COEFFICIENTS[p]
            offset = 1
        else:
            terms = centered.PROFILE[p]
            offset = 2
        old = [sum(c*comb(9-i, k)*offset**(9-i-k)
                   for i, c in enumerate(terms) if i+k <= 9) for k in range(10)]
        delta = [u-v for u, v in zip(old, new)]
        if not all(x > 0 for x in delta[:7]) or any(delta[8:]):
            raise ArithmeticError("coefficient comparison failed")
        if p == 24:
            if delta[7]:
                raise ArithmeticError("unexpected degree")
        else:
            # One sign change. Check the two integers next to the root.
            stop = {23: 41, 28: 45, 29: 85}[p]
            def gap(t):
                return sum(c*(t-1)**i for i, c in enumerate(delta))
            if delta[7] >= 0 or not gap(stop-1) > 0 > gap(stop):
                raise ArithmeticError("unexpected crossing")


def kernels(t, unit=False):
    m = t+1
    if unit and t % 2:
        raise ValueError("balanced signs require even t")
    w = [(-1)**j for j in range(t+2)] if unit else [-m]+[1]*m
    scale = 1 if unit else m
    maps = {}
    for r, h in ((0, 1), (0, 2), (1, 2)):
        digits = [j for j in range(t+2) if j not in (r, h)]
        a = [[int(i == v) - (w[v]//w[h])*int(i == h) for v in digits]
             for i in range(t+2)]
        b = [[(scale//w[v])*int(i == v) - (scale//w[r])*int(i == r)
              for v in digits] for i in range(t+2)]
        for s, mat in ((r, a), (h, b)):
            if [i for i, row in enumerate(mat) if not any(row)] != [s]:
                raise ArithmeticError("bad excluded point")
            if any(sum(x*y for x, y in zip(w, col)) for col in zip(*mat)):
                raise ArithmeticError("nonzero mean")
            maps[r, h, s] = mat
        for j, k in product(range(t), repeat=2):
            if sum(x*u[j]*v[k] for x, u, v in zip(w, a, b)) != scale*(j == k):
                raise ArithmeticError("nondual sections")
    return w, scale, maps


def execute(p, t, left, right, unit=False, cancel=True):
    """Return scaled products in row-major order, streaming retained points."""
    ell = ROWS[p][0][0].bit_count()
    n, side = t**ell, t+2
    size = 4*n*n if p == 8 else p*n*n
    if len(left) != size or len(right) != size:
        raise ValueError("wrong input size")
    w, scale, bank = kernels(t, unit)

    def entry(r, s, i, j):
        if p != 8:
            return (r*n+i)*n+j
        c = CODES[r]
        row, inner, col = (c >> 1) & 1, c >> 2, c & 1
        x, y = ((row, inner), (inner, col), (row, col))[s]
        return (x*n+i)*2*n+y*n+j

    def transform(r, s, v):
        sizes = [side if s == 2 else t]*(2*ell)
        for axis, j in enumerate(axes(p, r, s)):
            mat = bank[(*partners(p, r, j), s)]
            v = along(v, axis, tuple(zip(*mat)) if s == 2 else mat, sizes)
        return v

    data = [[], [], []]
    for r in range(p):
        for s, src in enumerate((left, right)):
            factor = sign(p, r, s) if cancel else 1
            v = [factor*src[entry(r, s, i, j)] for i, j in product(range(n), repeat=2)]
            data[s].append((transform(r, s, v), axes(p, r, s)))
        data[2].append(([0]*side**(2*ell), axes(p, r, 2)))

    def at(order):
        k = 0
        for j in order:
            k = side*k+point[j]
        return k

    gates = 0
    for ds, rows in patterns(ROWS[p]):
        options = [range(3, side)]*(3*ell)
        for s in SLOTS:
            for j in centered.bits(ds[s]):
                options[j] = (s,)
        x, y, z = [[data[s][r] for r in rows[s]] for s in SLOTS]
        for point in product(*options):
            a = sum(v[at(order)] for v, order in x)
            b = sum(v[at(order)] for v, order in y)
            value = a*b
            gates += 1
            for k in point:
                value *= w[k]
            for v, order in z:
                v[at(order)] += value
    if gates != rank_bound(p, t):
        raise ArithmeticError("unexpected number of products")
    out = [0]*size
    for r, (v, _) in enumerate(data[2]):
        decoded = transform(r, 2, v)
        for i, j in product(range(n), repeat=2):
            out[entry(r, 2, i, j)] += decoded[i*n+j]
    return out, scale**(3*ell)


def fixture(p, t, unit=False, packed=False):
    batch = 1 if p == 8 else p
    n = 2*t*t if p == 8 else t**ROWS[p][0][0].bit_count()
    rng = Random(1219+p+t)
    size = batch*n*n
    if packed and (p, t, unit) != (8, 2, True):
        raise ValueError("packed check only for the sign grid at order 8")
    for start in (range(0, size, 8) if packed else [0]):
        if packed:
            width = (2*(8**3*rank_bound(8, 2)+1)).bit_length()
            a = [1 << (width*size*(i-start)) if start <= i < start+8 else 0
                 for i in range(size)]
            b = [1 << (width*i) for i in range(size)]
        else:
            a, b = ([rng.randrange(-9, 10) for _ in range(size)] for _ in range(2))
        result, scale = execute(p, t, a, b, unit)
        expected = [scale*sum(a[u+i*n+k]*b[u+k*n+j] for k in range(n))
                    for u in range(0, size, n*n) for i, j in product(range(n), repeat=2)]
        if result != expected:
            raise ArithmeticError(f"incorrect output at p={p}, t={t}")
        if p == 8 and t == 3 and execute(p, t, a, b, unit, False)[0] == expected:
            raise ArithmeticError("broken sign control passed")
    print("passed", p, t, "signs" if unit else "integer", "packed" if packed else "dense")


def classify(stream):
    found, seen, summary = Counter(), set(), None
    for line in stream:
        if summary is not None:
            raise ValueError("data after trailer")
        if line.startswith("total "):
            _, n, k = line.split()
            summary = int(n), int(k)
            continue
        *flat, extra = map(int, line.split())
        rows = tuple(tuple(flat[i:i+3]) for i in range(0, 24, 3))
        if (len(flat) != 24 or rows in seen or rows[0] != ROWS[8][0]
                or any(len(set(col)) != 8 for col in zip(*rows))
                or any(a | b | c != 63 or any(x.bit_count() != 2 for x in (a, b, c))
                       for a, b, c in rows)):
            raise ValueError("malformed or duplicate support")
        if extra < 2 or extra+8 != sum(a[0] | b[1] | c[2] == 63
                                      for a, b, c in product(rows, repeat=3)):
            raise ValueError("incorrect partition count")
        seen.add(rows)
        found[coefficients(rows)] += 1
    best = coefficients(ROWS[8])
    if (summary != (15719584, 1088) or len(seen) != 1088 or ROWS[8] not in seen
            or found[best] != 224 or any(any(u < v for u, v in zip(q, best)) for q in found)):
        raise ArithmeticError("support minimum failed")
    for key in sorted(found):
        print(key, found[key])


if __name__ == "__main__":
    import argparse
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classify", action="store_true", help="read six_supports.c output")
    args = parser.parse_args()
    compare()
    for t in range(1, 18):
        kernels(t)
        if t % 2 == 0:
            kernels(t, True)
    fixture(8, 2, True, True)
    fixture(8, 3)
    fixture(8, 4, True)
    fixture(6, 3)
    for p in (12, 13, 14, 23, 24, 28, 29):
        fixture(p, 2, p % 2 == 0)
    if args.classify:
        classify(sys.stdin)
