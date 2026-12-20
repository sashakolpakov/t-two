"""A six-label tensor for a single product with four cancelling pairs.

The same four block transforms supply all eight leaves of a slot. The
coefficient check is independent of the projected addition count.
"""
from functools import cache
from itertools import product
from math import prod
from random import Random

from paired_six import along
from weighted_sections import kernels

SLOTS = range(3)
CODES = range(8)
LABELS = range(6)
ORDER = ((1, 2), (2, 0), (1, 0))  # row/inner, inner/column, row/column
POINTS = (16, 168, 372, 312, 114, 18, 1)
ADDS = (0, 104, 364, 376, 146, 22, 1)


def label(s, b):
    return 2*(s % 3)+b


def orientation(c):
    return (-1)**(c.bit_count() % 2)


def x(c, s):
    return (c & (7 ^ (1 << (s % 3)))).bit_count() % 2


def omit(c, s):
    e = orientation(c)
    return (label(s, x(c, s)), label(s+e, 1-x(c, s+e)))[::e]


def sign(c, s):
    return -1 if orientation(c) < 0 and x(c, 1) and s != 2 else 1


def block(c, s):
    return c & ~(1 << s)


OMIT = tuple(tuple(omit(c, s) for s in SLOTS) for c in CODES)
AXES = tuple(tuple(sum((OMIT[c][h] for h in ORDER[s]), ()) for s in SLOTS)
             for c in CODES)


def check_pairs():
    """Enumerate the 512 choices and match all surviving mixed products."""
    for c in CODES:
        if (sorted(sum(OMIT[c], ())) != list(LABELS)
                or prod(sign(c, s) for s in SLOTS) != 1):
            raise ArithmeticError("bad diagonal")
    for s in SLOTS:
        edges = {frozenset(row[s]) for row in OMIT}
        own = {2*s, 2*s+1}
        if edges != {frozenset((i, j)) for i in own for j in set(LABELS)-own}:
            raise ArithmeticError("not K2,4")
    extra = {ids for ids in product(CODES, repeat=3) if len(set(ids)) != 1
             and len(set().union(*(OMIT[c][s] for s, c in enumerate(ids)))) == 6}
    if len(extra) != 8:
        raise ArithmeticError("wrong mixed partition count")
    for a in product((0, 1), repeat=3):
        if sum(a) % 2 == 0:
            continue

        def perm(j):
            i, digit = divmod(j, 2)
            return label(i-1, digit ^ a[i] ^ a[i-1] ^ 1)

        def codes(e):
            return tuple(next(c for c in CODES if orientation(c) == e and
                         all(x(c, i) == (a[i] ^ (i == (s-e) % 3)) for i in SLOTS))
                         for s in SLOTS)

        plus, minus = codes(1), codes(-1)
        for ids in (plus, minus):
            extra.remove(ids)
        if sorted(map(perm, LABELS)) != list(LABELS):
            raise ArithmeticError("bad permutation")
        for s, (c, d) in enumerate(zip(plus, minus, strict=True)):
            if c ^ d != 1 << s or block(c, s) != block(d, s):
                raise ArithmeticError("wrong block argument")
            for h in SLOTS:
                if tuple(map(perm, OMIT[c][h])) != OMIT[d][h]:
                    raise ArithmeticError("incompatible ordered labels")
        if sum(prod(sign(c, s) for s, c in enumerate(ids)) for ids in (plus, minus)):
            raise ArithmeticError("wrong signs")
    if extra:
        raise ArithmeticError("unmatched partition")


@cache
def polynomials():
    """Count retained points, star additions and odd-length point scalings."""
    rank, weight = [0]*7, [0]*7
    adds = [[0]*7 for _ in SLOTS]
    for word in product(range(4), repeat=6):
        e = word.count(3)
        groups = []
        for s in SLOTS:
            d = {j for j in LABELS if word[j] == s}
            live = [set(row[s]) for row in OMIT if d.issubset(row[s])]
            if not live:
                break
            groups.append([sum(j in edge for edge in live) for j in (2*s, 2*s+1)])
        if len(groups) < 3:
            continue
        rank[e] += 1
        weight[e] += 0 in word
        for s, (a, b) in enumerate(groups):
            if a and b:
                adds[s][e] += 1
            for j, count in ((2*s, a), (2*s+1, b)):
                # This star omits j. Fill j with an ordinary point once.
                if count and word[j] == 3:
                    adds[s][e-1] += count-1
    if tuple(rank) != POINTS or any(tuple(h) != ADDS for h in adds):
        raise ArithmeticError("point or projection mismatch")
    return tuple(rank), tuple(adds[0]), tuple(weight)


@cache
def cost(t):
    """Point count and three map costs for the two-by-two block product."""
    if t < 2:
        raise ValueError("an ordinary point is required")
    r, h, odd = (sum(v*(t-1)**i for i, v in enumerate(row)) for row in polynomials())
    forward = h+4*(t-1+t % 2)*((t+1)**4-t**4)
    return r, forward, forward, forward+r-4*t**4+(t % 2)*odd


def execute(t, a, b, signed=True):
    """Literal small test. Reuse the four transformed blocks per slot.

    Stream the full grid, with a direct transpose for the test slot.
    Return (scale^6 * AB, scale^6). No floating point arithmetic.
    """
    q, n, side = t*t, 2*t*t, t+2
    weights, scale, bank = kernels(t, unit=t % 2 == 0)
    if len(a) != n*n or len(b) != n*n:
        raise ValueError("wrong input shape")

    def offset(c, s, i, j):
        row, inner, col = c >> 1 & 1, c >> 2, c & 1
        u, v = ((row, inner), (inner, col), (row, col))[s]
        return (u*q+i)*n+v*q+j

    def transform(s, v):
        sizes = [side if s == 2 else t]*4
        for axis, omitted in enumerate(h for h in ORDER[s] for _ in range(2)):
            matrix = bank[(*sorted(set(SLOTS)-{omitted}), s)]
            if s == 2:
                matrix = tuple(zip(*matrix))
            v = along(v, axis, matrix, sizes)
        return v

    blocks = {}
    for s in SLOTS:
        for c in CODES:
            if c != block(c, s):
                continue
            if s == 2:
                blocks[s, c] = [0]*side**4
            else:
                v = [(a, b)[s][offset(c, s, i, j)] for i, j in product(range(q), repeat=2)]
                blocks[s, c] = transform(s, v)

    def index(point, c, s):
        i = 0
        for j in AXES[c][s]:
            i = i*side+point[j]
        return i

    # Test structural availability directly from the six coordinates.
    count = 0
    for point in product(range(side), repeat=6):
        ids = [[c for c in CODES if all(point[j] != s for j in AXES[c][s])]
               for s in SLOTS]
        if not all(ids):
            continue
        v = prod(weights[h] for h in point)
        for s in (0, 1):
            v *= sum((sign(c, s) if signed else 1)
                     *blocks[s, block(c, s)][index(point, c, s)] for c in ids[s])
        for c in ids[2]:
            blocks[2, block(c, 2)][index(point, c, 2)] += v
        count += 1
    if count != cost(t)[0]:
        raise ArithmeticError("wrong occupancy")
    result = [0]*(n*n)
    for c in range(4):
        v = transform(2, blocks[2, c])
        for i, j in product(range(q), repeat=2):
            result[offset(c, 2, i, j)] = v[q*i+j]
    return result, scale**6


def check_execution(t):
    """Check all coefficients at t=2 and dense integer products at t=3,4."""
    n = 2*t*t
    m = n*n
    rng = Random(492+t)
    for start in (range(0, m, 4) if t == 2 else (0,)):
        if t == 2:
            # A coefficient has magnitude at most 8^3 per retained point.
            width = (2*(8**3*cost(t)[0]+1)).bit_length()
            a = [1 << (width*m*(i-start)) if start <= i < start+4 else 0
                 for i in range(m)]
            b = [1 << (width*i) for i in range(m)]
        else:
            a, b = ([rng.randrange(-8, 9) for _ in range(m)] for _ in range(2))
        actual, scale = execute(t, a, b)
        expected = [scale*sum(a[i*n+h]*b[h*n+j] for h in range(n))
                    for i, j in product(range(n), repeat=2)]
        if actual != expected:
            raise ArithmeticError(f"wrong product at t={t}")
        if t == 3 and execute(t, a, b, False)[0] == expected:
            raise ArithmeticError("unsigned control passed")
    print("coefficient" if t == 2 else "dense", "check passed at order", n, flush=True)


if __name__ == "__main__":
    check_pairs()
    print("Four cancelling pairs and all eight diagonal signs verified")
    for length in (2, 3, 4):
        check_execution(length)
    print("point, star and odd weight coefficients", polynomials())
    print("t=16 costs", cost(16))
