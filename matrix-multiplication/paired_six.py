"""A six-coordinate tensor contraction for a single product of order 2t^2.

Eight rows use the eight classical block triples. Two non-diagonal
contractions have equal block arguments and opposite signs. All costs
in this file count bilinear products, excluding linear maps.
"""
from collections import Counter
from itertools import combinations, permutations, product
from random import Random

from centered import parse


ROWS = parse("""
01 23 45
02 14 35
12 34 05
03 25 14
04 15 23
34 05 12
15 24 03
35 01 24
""")
# Bits in increasing order are the outer column, row, inner index.
CODES = (0, 3, 2, 1, 6, 5, 4, 7)
SIGMA = (3, 0, 5, 2, 1, 4)
PAIR = ((0, 6, 1), (3, 4, 7))
SPARSE = frozenset({(6, 0, 0), (7, 0, 0)})
LABELS = range(6)
SLOTS = range(3)
ALL = (1 << len(LABELS))-1


def labels(mask):
    return tuple(j for j in LABELS if mask >> j & 1)


def axes(r, s):
    # A uses row and inner, B inner and column, test slot row and column.
    a, b = ((1, 2), (2, 0), (1, 0))[s]
    if r in PAIR[1]:
        source = PAIR[0][PAIR[1].index(r)]
        return tuple(SIGMA[j] for j in axes(source, s))
    return labels(ROWS[r][a])+labels(ROWS[r][b])


def block(r, s):
    return CODES[r] & ~(1 << s)


def sign(r, s):
    return -1 if r == 0 and s in (0, 1) else 1


def rank_bound(t):
    if t < 1:
        raise ValueError("digit size must be positive")
    return (t+7)*(t+1)**5 - (t+1)**4


def sections(r, s, j):
    """Use P and mQ, or the one-point embedding E paired with P."""
    a, b = (k for k in SLOTS if not ROWS[r][k] >> j & 1)
    if s not in (a, b):
        raise ValueError("inactive coordinate")
    # Make the slot of each exceptional row involved in the cancellation
    # primal on all its active axes. Its opposite may be sparse or dual.
    if r in (PAIR[0][b], PAIR[1][b]):
        a, b = b, a
    if s == a:
        return "P"
    return "mE" if (r, s, j) in SPARSE else "mQ"


def dead_faces(mask):
    """For each slot return its minimal excluded set, if any."""
    for s in SLOTS:
        participants = [r for r, row in enumerate(ROWS) if row[s] & mask == mask]
        if not participants:
            raise ArithmeticError("empty correction")
        if all(any((r, s, j) in SPARSE for j in LABELS) for r in participants):
            yield s, tuple(sorted({j for r, k, j in SPARSE if s == k and r in participants}))


def incidence():
    if sorted(CODES) != list(range(8)) or sorted(SIGMA) != list(LABELS):
        raise ArithmeticError("bad outer assignment or permutation")
    for u, v, w in ROWS:
        if any(x.bit_count() != 2 for x in (u, v, w)) or u | v | w != ALL:
            raise ArithmeticError("invalid tripartition")
    if any(len(set(col)) != len(ROWS) for col in zip(*ROWS)):
        raise ArithmeticError("repeated omission pair")
    for r in range(8):
        for s in SLOTS:
            if set(axes(r, s)) != set(labels(ALL ^ ROWS[r][s])):
                raise ArithmeticError("invalid ordered axes")
        for j in LABELS:
            pair = tuple(sections(r, s, j) for s in SLOTS if not ROWS[r][s] >> j & 1)
            if (sorted(pair) not in (["P", "mQ"], ["P", "mE"]) or
                    any((sections(r, s, j) == "mE") != ((r, s, j) in SPARSE)
                        for s in SLOTS if not ROWS[r][s] >> j & 1)):
                raise ArithmeticError("nondual sections")
    if len({(r, s) for r, s, j in SPARSE}) != len(SPARSE):
        raise ArithmeticError("multiple exclusions in a single row and slot")
    faces = {j: list(dead_faces(1 << j)) for j in LABELS}
    if list(dead_faces(0)) or faces != {
            0: [], 1: [], 2: [], 3: [], 4: [], 5: [(0, (0,))]}:
        raise ArithmeticError("wrong correction faces")
    counts, replicated = Counter(), Counter()
    extra = []
    for idx in product(range(8), repeat=3):
        a, b, c = (ROWS[r][s] for s, r in enumerate(idx))
        if any((mask >> j & 1) and (idx[s], s, j) not in SPARSE
               for s, mask in enumerate((b & c & ~a, c & a & ~b, a & b & ~c))
               for j in LABELS):
            counts["centered"] += 1
            continue
        repeat = a & b & c
        if repeat:
            if repeat.bit_count() != 1:
                raise ArithmeticError("singleton corrections do not suffice")
            replicated[repeat] += 1
            counts["replicated"] += 1
            continue
        if len(set(idx)) == 1:
            if sign(idx[0], 0)*sign(idx[1], 1)*sign(idx[2], 2) != 1:
                raise ArithmeticError("wrong diagonal sign")
            counts["diagonal"] += 1
        else:
            counts["paired"] += 1
            extra.append(idx)
    expected = {1 << j: c for j, c in enumerate((8, 8, 11, 8, 11, 12))}
    if set(extra) != set(PAIR) or replicated != expected:
        raise ArithmeticError(f"unexpected surviving interactions {extra} {counts} {replicated}")
    for s, (r, u) in enumerate(zip(*PAIR)):
        if block(r, s) != block(u, s):
            raise ArithmeticError("the paired terms use different blocks")
        # Check ordered axes. Equality of the two sets would be insufficient.
        if (tuple(SIGMA[j] for j in axes(r, s)) != axes(u, s) or
                any(sections(r, s, j) != sections(u, s, SIGMA[j]) for j in axes(r, s))):
            raise ArithmeticError("digit orders disagree")
    if sum(sign(a, 0)*sign(b, 1)*sign(c, 2) for a, b, c in PAIR):
        raise ArithmeticError("uncancelled disjoint terms")
    return counts


def independent_limit():
    """Exhaust balanced supports with no off-diagonal disjoint triple.

    Fix the first row 01/23/45 by label symmetry. A new projection c
    must avoid all complements of pairs of previous projections a,b
    from the two other slots. Two slots from one new row force the
    third projection to agree, so distinct columns exclude that case.
    """
    pairs = tuple(sum(1 << i for i in q) for q in combinations(LABELS, 2))
    candidates = tuple((a, b, ALL ^ a ^ b) for a, b in permutations(pairs, 2) if not a & b)
    if candidates[0] != ROWS[0] or len(candidates) != 90:
        raise ArithmeticError("bad normalization")
    containing = [{a: sum(1 << i for i, row in enumerate(candidates) if row[s] == a)
                   for a in pairs} for s in SLOTS]
    conflict = [0]*len(candidates)
    for i, row in enumerate(candidates):
        for s in SLOTS:
            conflict[i] |= containing[s][row[s]]
    cross = [[0]*90 for _ in candidates]
    for i, a in enumerate(candidates):
        for j, b in enumerate(candidates[:i]):
            for s in SLOTS:
                for x, y in ((a, b), (b, a)):
                    left, right = x[s-1], y[s-2]
                    if not left & right:
                        cross[i][j] |= containing[s][ALL ^ left ^ right]
    totals = Counter()

    def visit(chosen, available):
        totals[len(chosen)] += 1
        while available:
            bit = available & -available
            available ^= bit
            i = bit.bit_length()-1
            child = available & ~conflict[i]
            for j in chosen:
                child &= ~cross[i][j]
            visit(chosen+(i,), child)

    visit((0,), ((1 << 90)-1) & ~conflict[0])
    if max(totals) != 6 or totals[6] != 10232:
        raise ArithmeticError(f"unexpected support counts {totals}")
    return totals


def kernels(t):
    """Integer matrices P, (t+1)Q and (t+1)E, with the origin at t."""
    p = [[int(i == j)-int(i == t) for j in range(t)] for i in range(t+1)]
    q = [[(t+1)*int(i == j)-1 for j in range(t)] for i in range(t+1)]
    e = [[int(i == j) for j in range(t)] for i in range(t+1)]
    return {"P": p, "mQ": q,
            "mE": [[(t+1)*x for x in row] for row in e]}


def along(x, axis, matrix, sizes):
    out = []
    stride = 1
    for side in sizes[axis+1:]:
        stride *= side
    old = sizes[axis]
    for start in range(0, len(x), old*stride):
        for row in matrix:
            for k in range(stride):
                out.append(sum(a*x[start+k+j*stride] for j, a in enumerate(row) if a))
    sizes[axis] = len(matrix)
    return out


def execute(t, a, b, cancel=True):
    """Apply the actual maps to integers and return (t+1)^6 AB.

    The third map is applied transposed. Marginalize its two omitted
    indices during traversal to keep memory proportional to (t+1)^4.
    """
    m, h, n = t+1, t*t, 2*t*t
    if len(a) != n*n or len(b) != n*n:
        raise ValueError("wrong dense input length")
    bank = kernels(t)

    def matrices(r, s):
        return [bank[sections(r, s, j)] for j in axes(r, s)]

    def extract(r, s):
        u = CODES[r]
        row, inner, col = (u >> 1) & 1, u >> 2, u & 1
        x, y, data = (row, inner, a) if s == 0 else (inner, col, b)
        return [data[n*(x*h+i)+y*h+j] for i in range(h) for j in range(h)]

    actions = [[], [], []]
    for r in range(8):
        for s in SLOTS:
            if s < 2:
                v, sizes = extract(r, s), [t]*4
                for k, op in enumerate(matrices(r, s)):
                    v = along(v, k, op, sizes)
            else:
                v = [0]*m**4
            actions[s].append((v, axes(r, s), sign(r, s) if cancel else 1))

    def at(point, order):
        i, j, k, l = order
        return ((point[i]*m+point[j])*m+point[k])*m+point[l]

    gates = 0
    for mask in [0]+[1 << j for j in LABELS]:
        groups = [[triple for r, triple in enumerate(slot) if ROWS[r][s] & mask == mask]
                  for s, slot in enumerate(actions)]
        faces = list(dead_faces(mask))
        for point in product(*[(0,) if mask >> j & 1 else range(m) for j in LABELS]):
            if any(all(point[j] == t for j in labels) for _, labels in faces):
                continue
            x = sum(c*v[at(point, order)] for v, order, c in groups[0])
            y = sum(c*v[at(point, order)] for v, order, c in groups[1])
            z = x*y
            gates += 1
            if mask:
                z *= -m
            for v, order, c in groups[2]:
                v[at(point, order)] += c*z
    if gates != rank_bound(t):
        raise ArithmeticError("unexpected number of products")
    result = [0]*(n*n)
    for r, (values, _, _) in enumerate(actions[2]):
        key = block(r, 2)
        sizes = [m]*4
        for k, op in enumerate(matrices(r, 2)):
            values = along(values, k, tuple(zip(*op)), sizes)
        x, y = key >> 1, key & 1
        for i, j in product(range(h), repeat=2):
            result[n*(x*h+i)+y*h+j] += values[h*i+j]
    return result


def fixture(t, packed=False):
    n, m = 2*t*t, t+1
    if packed:
        # One digit for each ordered pair of input coordinates. The
        # coefficient bound applies separately to each output entry.
        bound = 8**3 * m**12 * (m**6 + 6*m**5*m) + m**6
        width = (2*bound).bit_length()
        a = [1 << (width*n*n*i) for i in range(n*n)]
        b = [1 << (width*j) for j in range(n*n)]
    else:
        rng = Random(4577+t)
        a, b = ([rng.randrange(-10, 11) for _ in range(n*n)] for _ in range(2))
    expected = [m**6*sum(a[n*i+k]*b[n*k+j] for k in range(n))
                for i, j in product(range(n), repeat=2)]
    if execute(t, a, b) != expected:
        raise ArithmeticError("incorrect full matrix product")
    if t == 2 and execute(t, a, b, cancel=False) == expected:
        raise ArithmeticError("missing negative control")
    print(f"t={t} order {n} exact", f"all {n**6} coefficients" if packed else f"{n*n} entries")


if __name__ == "__main__":
    print("surviving terms and exclusions", dict(incidence()))
    print("normalized independent supports", dict(sorted(independent_limit().items())))
    fixture(2, packed=True)
    for size in (2, 3, 4):
        fixture(size)
