"""Exact aggregation with different excluded points in the two partner slots."""
from collections import Counter
from functools import cache
from itertools import product

from centered import parse, bits

# Solomonik and Bläser Table 8, ex14, in the original row order.
ROWS = parse("""
067 123 458
678 124 035
267 134 058
012 357 468
127 345 068
128 347 056
178 245 036
028 147 356
167 235 048
018 237 456
068 127 345
168 257 034
026 157 348
027 145 368
""")
# A leaf is a zero-based row number. At a fork broadcast only the needed axes.
TREES = (
    (((((11, 6), 5), (8, 4)), (((10, 9), 7), ((13, 12), 3))), ((2, 1), 0)),
    ((((((11, 10), 9), (12, 7)), (5, 3)), (((13, 6), 4), (2, 1))), (8, 0)),
    ((((13, 12), (11, 6)), (((9, 7), 5), (10, 1))), (((8, 4), 2), (3, 0))),
)
COEFFICIENTS = {
    14: (14, 342, 1566, 3024, 3060, 1809, 654, 144, 18, 1),
    13: (13, 300, 1425, 2850, 2961, 1782, 651, 144, 18, 1),
}


def rank_bound(p, t):
    if t < 1:
        raise ValueError("nonpositive digit length")
    return sum(v*(t-1)**k for k, v in enumerate(COEFFICIENTS[p]))


def shadow(rows, omit=0):
    return {d ^ omit for v in rows for d in range(512)
            if d & v == d and d & omit == omit}


CENTERS = tuple(sum(1 << j for j in range(9) if not any(v >> j & 1 for v in col))
                for col in zip(*ROWS))


def certificate(p):
    rows = ROWS[-p:]
    if p not in COEFFICIENTS or len(rows) != p:
        raise ValueError("unsupported batch size")
    if set(CENTERS) != {56, 321, 134} or sum(CENTERS) != 511:
        raise ArithmeticError("expected one always-active slot per coordinate")
    for u, v, w in rows:
        if u | v | w != 511 or any(x.bit_count() != 3 for x in (u, v, w)):
            raise ArithmeticError("invalid partition")
    for i, j, k in product(range(p), repeat=3):
        a, b, c = rows[i][0], rows[j][1], rows[k][2]
        if bool(a & b | b & c | a & c) == (i == j == k):
            raise ArithmeticError("mixed contraction survives")
    freq = Counter()
    for a, b, c in product(*(shadow(col) for col in zip(*rows))):
        if not (a & b | a & c | b & c):
            freq[9-(a | b | c).bit_count()] += 1
    if tuple(freq[j] for j in range(10)) != COEFFICIENTS[p]:
        raise ArithmeticError("incorrect polynomial")
    return rows


@cache
def tree_stats(tree, slot, t):
    """Return addition count, row ids, omitted set, nonzero table length."""
    m = t+1
    if isinstance(tree, int):
        return 0, (tree,), ROWS[tree][slot], m**3*t**3
    a, left, u, x = tree_stats(tree[0], slot, t)
    b, right, v, y = tree_stats(tree[1], slot, t)
    omit = u & v
    rows = left+right
    masks = shadow([ROWS[i][slot] for i in rows], omit)
    size = m**3*sum(t**(6-omit.bit_count()-d.bit_count()) for d in masks)
    adds = x*m**((u ^ omit).bit_count()) + y*m**((v ^ omit).bit_count()) - size
    return a+b+adds, rows, omit, size


@cache
def linear(t):
    """Upper bound in real operations on the three maps, before block scaling."""
    stats = [tree_stats(tree, j, t) for j, tree in enumerate(TREES)]
    if any(sorted(ids) != list(range(14)) or omit for _, ids, omit, _ in stats):
        raise ArithmeticError("malformed sum tree")
    stems = 42*sum((t+1)**i*t**(6-i) for i in range(3))
    return 2*(sum(x[0] for x in stats)+stats[2][3]-14*t**6+stems)


def workspace(t):
    """Resident internal cache lengths in blocks, excluding leaves and scratch."""
    order = (6, 2, 5, 4, 3, 0, 8, 1, 7)

    def powers(tree, slot):
        if isinstance(tree, int):
            return
        omit = bits(tree_stats(tree, slot, t)[2])
        if omit:
            yield 9-len(omit)-min(order.index(label) for label in omit)
        for child in tree:
            yield from powers(child, slot)

    counts = Counter(e for j, tree in enumerate(TREES) for e in powers(tree, j))
    return sum(num*(t+1)**e for e, num in counts.items()), counts


def aligned(t):
    """Charge the same excluded point for both partners on each axis."""
    sets = [shadow(col) for col in zip(*ROWS)]
    return sum(t**(9-x.bit_count()) for x in range(512)
               if all((x & ~h) in good for h, good in zip(CENTERS, sets)))


def execute(t, k, x, y):
    """Integer arrays with a final axis for one or two real components."""
    import numpy as np

    p, width = len(x), x.shape[-1]
    rows = certificate(p)
    m, q = t+1, t**3
    if width not in (1,2) or x.shape != (p,q*k,q*k,width) or y.shape != x.shape:
        raise ValueError("invalid input shape")
    x, y = x.astype(object), y.astype(object)
    maps = {}
    for i, row in enumerate(rows):
        for b in range(9):
            center = next(s for s in range(3) if CENTERS[s] >> b & 1)
            others = [s for s in range(3) if s != center]
            s = next(s for s in others if not row[s] >> b & 1)
            root = others.index(s)
            e = np.insert(np.eye(t, dtype=object), root, 0, axis=0)
            a = e.copy()
            a[root] = -1
            if np.any(a.sum(0)) or not np.array_equal(a.T @ e, np.eye(t)):
                raise ArithmeticError("bad dual pair")
            maps[i, b, center] = a
            maps[i, b, s] = e

    def apply(v, mat, j):
        return np.moveaxis(np.tensordot(mat, v, axes=(1, j)), 0, j)

    def encode(v, ids, i, s):
        z = v.reshape(q, k, q, k, width).transpose(0, 2, 1, 3, 4).reshape((t,)*6+(k, k, width))
        for j, b in enumerate(ids):
            z = apply(z, maps[i, b, s], j)
        return z.transpose((*np.argsort(ids), 6, 7, 8)).reshape(
            tuple(m if b in ids else 1 for b in range(9))+(k, k, width))

    def visit(node, s, arrays):
        if isinstance(node, int):
            i = node-(14-p)
            if i < 0:
                return None
            masks = [(maps[i, b, s] != 0).any(axis=1) if (i, b, s) in maps
                     else np.ones(1, dtype=bool) for b in range(9)]
            support = masks[0]
            for mask in masks[1:]:
                support = np.logical_and.outer(support, mask)
            return support, arrays[i] if arrays is not None else None, 0
        u, v = (visit(child, s, arrays) for child in node)
        if u is None or v is None:
            return u if v is None else v
        overlap = np.count_nonzero(u[0] & v[0])
        return (u[0] | v[0], None if arrays is None else u[1]+v[1],
                u[2]+v[2]+overlap)

    left = [encode(v, bits(b)+bits(c), i, 0) for i, (v, (_, b, c)) in enumerate(zip(x, rows))]
    right = [encode(v, bits(c)+bits(a), i, 1) for i, (v, (a, _, c)) in enumerate(zip(y, rows))]
    slots = [visit(tree, s, arrays) for s, (tree, arrays) in
             enumerate(zip(TREES, (left, right, None)))]
    if p == 14:
        for s, (mask, _, additions) in enumerate(slots):
            work, _, _, size = tree_stats(TREES[s], s, t)
            if (work, size) != (additions, np.count_nonzero(mask)):
                raise ArithmeticError("sum-tree count differs from actual supports")
    keep = slots[0][0] & slots[1][0] & slots[2][0]
    if np.count_nonzero(keep) != rank_bound(p, t):
        raise ArithmeticError("structural product count mismatch")
    z = np.zeros((m,)*9+(k, k, width), dtype=object)
    z[keep] = point_products(slots[0][1][keep], slots[1][1][keep])
    out = []
    for i, (a, b, c) in enumerate(rows):
        value = z.sum(axis=tuple(bits(c)))
        axes = bits(a | b)
        for j, label in enumerate(axes):
            value = apply(value, maps[i, label, 2].T, j)
        order = [axes.index(label) for label in bits(b)+bits(a)]
        blocks = value.transpose((*order, 6, 7, 8)).reshape(q, q, k, k, width)
        out.append(blocks.transpose(0, 2, 1, 3, 4).reshape(q*k, q*k, width))
    return np.stack(out)


def point_products(x, y):
    import numpy as np

    a, c = x[...,0], y[...,0]
    p = a @ c
    if x.shape[-1] == 1:
        return p[...,None]
    b, d = x[...,1], y[...,1]
    q = b @ d
    r = (a+b) @ (c+d)
    return np.stack((p-q, r-p-q), axis=-1)


def fixture(p, t, k):
    """Use noncommuting Gaussian integer blocks at k=2 and real scalars at k=1."""
    import numpy as np

    q, width = t**3, k
    rng = np.random.default_rng(3814+p+t+k)
    x, y = rng.integers(-3, 4, (2,p,q*k,q*k,width)).astype(object)
    z = execute(t,k,x,y)
    if width == 1:
        expected = (x[...,0] @ y[...,0])[...,None]
    else:
        a, b, c, d = (v[...,j] for v in (x,y) for j in (0,1))
        expected = np.stack((a@c-b@d, a@d+b@c), axis=-1)
    if not np.array_equal(z, expected):
        raise ArithmeticError("incorrect blocked outputs")
    print(f"{p} products of order {q*k}, {rank_bound(p,t)} blocks of order {k}, "
          f"all {p*(q*k)**2} outputs exact")


if __name__ == "__main__":
    for p in (13, 14):
        fixture(p, 2, 2)
        fixture(p, 3, 1)
    print("Aligned and full grids at t=8:", aligned(8), 9**9)
    print("Internal table bound and powers:", workspace(8))
    print(f"14 products of order 512: {rank_bound(14,8)} products, {linear(8)} real map operations")
