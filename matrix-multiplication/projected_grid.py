"""Two-cover support and live projections on nine cyclic torsors.

prove() prices the circuits by counting ternary patterns. execute() uses
the actual points, including the transposed tree, on small integer examples.
"""
from functools import cache
from itertools import combinations, product

from centered import bits, parse
import sparse_grid


TWELVE = parse("""
478 016 235
367 028 145
567 018 234
568 127 034
468 027 135
347 068 125
356 278 014
456 078 123
458 167 023
348 267 015
678 012 345
345 678 012
""")
TREES = (
    (((((11, 9), 5), (8, 7)), (4, 0)), (((10, 2), 1), (6, 3))),
    (((((11, 9), 8), (7, 6)), (4, 3)), (((10, 2), 0), (5, 1))),
    (((((11, 9), 6), (7, 5)), (4, 1)), (((10, 3), 2), (8, 0))),
)
GRIDS = {
    12: (TWELVE, TREES, (7, 56, 448)),
    14: (sparse_grid.ROWS, sparse_grid.TREES, sparse_grid.CENTERS),
}
# Ascending powers of t-1. The last three polynomials count tree sums
# before transposition, excluding the individual centering maps.
TWELVE_H = (0, 129, 1062, 2757, 3324, 2153, 800, 172, 20, 1)
FOURTEEN_H = (0, 198, 1614, 4107, 4926, 3240, 1250, 285, 36, 2)
EXPECTED = {
    12: ((12, 261, 1290, 2679, 2862, 1755, 648, 144, 18, 1),) + (TWELVE_H,)*3,
    14: (sparse_grid.COEFFICIENTS[14], (0, 196) + FOURTEEN_H[2:],
         FOURTEEN_H, FOURTEEN_H),
}


def leaves(tree):
    if isinstance(tree, int):
        return [tree]
    return leaves(tree[0]) + leaves(tree[1])


def verify_support(p):
    rows, trees, centers = GRIDS[p]
    if len(rows) != p or any(sorted(leaves(tree)) != list(range(p)) for tree in trees):
        raise ArithmeticError("invalid tree leaves")
    if any(c.bit_count() != 3 for c in centers) or centers[0] | centers[1] | centers[2] != 511:
        raise ArithmeticError("invalid center groups")
    for row in rows:
        if (row[0] | row[1] | row[2] != 511 or
                any(u.bit_count() != 3 or u & c for u, c in zip(row, centers))):
            raise ArithmeticError("invalid omission tripartition")
    for i, j, k in product(range(p), repeat=3):
        u, v, w = rows[i][0], rows[j][1], rows[k][2]
        if bool(u & v | u & w | v & w) == (i == j == k):
            raise ArithmeticError("incorrect mixed product")
    hits = []
    for col in zip(*rows):
        hit = next(labels for size in range(1, 4)
                   for labels in combinations(range(9), size)
                   if all(u & sum(1 << j for j in labels) for u in col))
        hits.append(hit)
    if any(len(h) != (2 if p == 12 else 3) for h in hits):
        raise ArithmeticError("unexpected minimum number of hitting labels")
    return hits


@cache
def prove(p):
    verify_support(p)
    rows, trees, centers = GRIDS[p]
    partners = [[s for s, c in enumerate(centers) if not c >> j & 1] for j in range(9)]
    polynomials = [[0]*10 for _ in range(4)]
    for word in product(range(3), repeat=9):
        d = [0]*3
        for j, letter in enumerate(word):
            if letter < 2:
                d[partners[j][letter]] |= 1 << j
        if any(all(mask & ~u for u in col) for mask, col in zip(d, zip(*rows))):
            continue
        e = word.count(2)
        polynomials[0][e] += 1
        excluded = d[0] | d[1] | d[2]
        for s, tree in enumerate(trees):
            def visit(node):
                if isinstance(node, int):
                    u = rows[node][s]
                    return not d[s] & ~u, u
                left, a = visit(node[0])
                right, b = visit(node[1])
                omit = a & b
                # An assignment has a live extension iff putting ordinary
                # points in all omitted positions gives one.
                if left and right and not omit & excluded:
                    polynomials[1+s][e-omit.bit_count()] += 1
                return left or right, omit

            if visit(tree) != (True, 0):
                raise ArithmeticError("incorrect aggregate occupancy")
    result = tuple(map(tuple, polynomials))
    if result != EXPECTED[p]:
        raise ArithmeticError(f"polynomial mismatch for {p}: {result}")
    return result


@cache
def cost(p, t):
    """Products and three scalar map charges for block lifting."""
    if t < 2:
        raise ValueError("live projection requires an ordinary point")
    r, h, g, z = (sum(a*(t-1)**j for j, a in enumerate(poly)) for poly in prove(p))
    stem = p*(t-1)*sum((t+1)**i*t**(5-i) for i in range(3))
    return r, h+stem, g+stem, z+stem+r-p*t**6


def execute(t, x, y):
    """Dense integer simulation. Count live additions independently of values."""
    import numpy as np
    x, y = np.asarray(x, dtype=object), np.asarray(y, dtype=object)
    p, a, b, width = x.shape
    c = y.shape[2]
    q, m = t**3, t+1
    if (y.shape != (p,b,c,width) or width not in (1, 2) or
            any(not v or v % q for v in (a,b,c))):
        raise ValueError("invalid block sizes")
    r = cost(p, t)[0]
    rows, trees, centers = GRIDS[p]
    slots = {}
    for i, row in enumerate(rows):
        for j in range(9):
            center = next(s for s in range(3) if centers[s] >> j & 1)
            partners = [s for s in range(3) if s != center]
            partner = next(s for s in partners if not row[s] >> j & 1)
            root = partners.index(partner)
            e = np.insert(np.eye(t, dtype=object), root, 0, axis=0)
            f = e.copy()
            f[root] = -1
            slots[i,j,center], slots[i,j,partner] = f, e

    def apply(value, matrix, axis):
        return np.moveaxis(np.tensordot(matrix, value, axes=(1,axis)), 0, axis)

    def encode(value, labels, i, s):
        h, k = (v//q for v in value.shape[:2])
        blocks = value.reshape(q,h,q,k,width).transpose(0,2,1,3,4)
        z = blocks.reshape((t,)*6+(h,k,width))
        for j, label in enumerate(labels):
            z = apply(z, slots[i,label,s], j)
        return z.transpose((*np.argsort(labels),6,7,8)).reshape(
            tuple(m if j in labels else 1 for j in range(9))+(h,k,width))

    masks = {}

    def support(node, s):
        if isinstance(node, int):
            mask = np.ones((1,)*9, dtype=bool)
            for j in range(9):
                if (node,j,s) in slots:
                    axis = (slots[node,j,s] != 0).any(axis=1)
                    mask = mask & axis.reshape((1,)*j+(m,)+(1,)*(8-j))
        else:
            mask = support(node[0], s) | support(node[1], s)
        masks[node,s] = mask
        return mask

    left, right, test = (support(tree,s) for s, tree in enumerate(trees))
    live = left & right & test
    if np.count_nonzero(live) != r:
        raise ArithmeticError("wrong grid cardinality")
    for (node,s), mask in masks.items():
        axes = tuple(j for j,k in enumerate(mask.shape) if k == 1)
        masks[node,s] = mask & live.any(axis=axes, keepdims=True)

    def expand(mask):
        return mask[...,None,None,None]

    sums = [0]*3

    def forward(node, s):
        mask = masks[node,s]
        if isinstance(node, int):
            u, v, w = rows[node]
            z = (encode(x[node], bits(v)+bits(w), node, 0) if s == 0 else
                 encode(y[node], bits(w)+bits(u), node, 1))
        else:
            l, h = node
            sums[s] += np.count_nonzero(mask & masks[l,s] & masks[h,s])
            z = forward(l,s) + forward(h,s)
        return np.where(expand(mask), z, 0)

    # Dense zero storage here permits an independent simulation of the
    # pruned addition circuit without depending on a sparse array library.
    z = np.zeros((m,)*9+(a//q,c//q,width), dtype=object)
    z[live] = sparse_grid.point_products(forward(trees[0],0)[live], forward(trees[1],1)[live])
    out = np.empty((p,a,c,width), dtype=object)

    def transpose(node, data):
        if isinstance(node, int):
            u, v, _ = rows[node]
            labels = bits(u | v)
            value = data.reshape((m,)*6+data.shape[-3:])
            for j, label in enumerate(labels):
                value = apply(value, slots[node,label,2].T, j)
            order = [labels.index(label) for label in bits(v)+bits(u)]
            blocks = value.transpose((*order,6,7,8)).reshape(q,q,a//q,c//q,width)
            out[node] = blocks.transpose(0,2,1,3,4).reshape(a,c,width)
            return
        mask = masks[node,2]
        l, h = node
        sums[2] += np.count_nonzero(mask & masks[l,2] & masks[h,2])
        for child in node:
            into = masks[child,2]
            axes = tuple(j for j in range(9) if into.shape[j] < mask.shape[j])
            if not np.array_equal((mask & into).any(axis=axes, keepdims=True), into):
                raise ArithmeticError("unreachable projected entry")
            transpose(child, np.where(expand(into), data, 0).sum(axis=axes, keepdims=True))

    transpose(trees[2], z)
    for s, poly in enumerate(prove(p)[1:]):
        if sums[s] != sum(a*(t-1)**i for i,a in enumerate(poly)):
            raise ArithmeticError("live sum count mismatch")
    return out


def fixture(p, t, i, j, l, width):
    import numpy as np
    rng = np.random.default_rng(450*p+30*t+width)
    q = t**3
    x = rng.integers(-3, 4, (p,q*i,q*j,width)).astype(object)
    y = rng.integers(-3, 4, (p,q*j,q*l,width)).astype(object)
    z = execute(t, x, y)
    a, c = x[...,0], y[...,0]
    if width == 2:
        b, d = x[...,1], y[...,1]
        expected = np.stack((a@c-b@d, a@d+b@c), axis=-1)
    else:
        expected = (a@c)[...,None]
    if not np.array_equal(z, expected):
        raise ArithmeticError("inexact product")
    print(f"p={p}, t={t}, blocks {i} by {j} by {l}, width {width}, {z.size//width} entries exact")


if __name__ == "__main__":
    for size in GRIDS:
        print(f"p={size}, hits {verify_support(size)}, t=7 {cost(size,7)}, t=8 {cost(size,8)}")
        fixture(size, 2, 2, 3, 2, 2)
        fixture(size, 2, 3, 1, 2, 1)
        fixture(size, 3, 1, 1, 1, 1)
