"""Unequal digit and block dimensions for the 23-product centered batch.

Enumerate the order-4096 and order-6144 schedules and run a small unequal-size instance
with every correction and the same outer-term assignments. NumPy required.
"""

from collections import Counter
from functools import cache
from itertools import permutations
from math import prod

import check
from batch_compare import BASES, square, winograd
from centered import bits, certificate, SUPPORTS
from order_cover import blocks


# Each map sends outer term index -> batch row index. Axis order gives the
# indices of the three masks supplying row, contracted and column digits.
PLANS = {
    (4096, "bilinear"): (
        ((1331, 1434, 1331),)*3,
        (0,), (0, 1, 2),
        (0, 1, 3, 7, 2, 5, 4, 9, 10, 17, 6, 12, 18, 8, 11, 13, 14, 19, 15, 16, 22, 20, 21),
    ),
    (6144, "bilinear"): (
        ((2088, 2028, 2028), (2028, 2028, 2088), (2088, 2028, 2028)),
        (3, 8), (0, 1, 2),
        (3, 0, 5, 19, 7, 6, 11, 12, 8, 13, 9, 1, 16, 14, 18, 20, 2, 21, 10, 22, 17, 15, 4),
    ),
    (6144, "mixed"): (
        ((2028, 2028, 2088),) * 3,
        (3, 8), (0, 2, 1),
        (18, 0, 3, 1, 7, 6, 2, 9, 10, 11, 12, 16, 13, 14, 17, 19, 21, 22, 8, 20, 15, 5, 4),
    ),
}


def outer():
    # Tensor slots are A_ij, B_jk, C_ki. Verify all 3^6 coefficients.
    terms = [(check.coordinate_form(row),)*3 for row in check.CUBES]
    for key in sorted(check.ORBITS):
        a, b, c = map(check.coordinate_form, check.ORBITS[key])
        terms.extend(((a, b, c), (b, c, a), (c, a, b)))
    actual = Counter()
    for term in terms:
        check.add_product(actual, term)
    if len(terms) != 23 or actual != check.trace_tensor(3):
        raise ArithmeticError("invalid size-three tensor")
    return terms


def shape(term, partitions):
    # The two adjacent slots using index i have zero support above these
    # respective lengths. Terms with an index beyond either limit vanish.
    return tuple(min(max(width[u//3] for u in term[i]),
                     max(width[v%3] for v in term[i-1]))
                 for i, width in enumerate(partitions))


def capacities(row, digits):
    return tuple(prod(digits[j] for j in bits(mask)) for mask in row)


def aggregate_cost(digits):
    return sum(prod(t+1 for j, t in enumerate(digits) if not (d >> j & 1))
               for d in certificate(23))


@cache
def rectangle(size, mixed, extended):
    offers = [(1, 1), *BASES.items()]
    if extended:
        offers += [(d, blocks(d)) for d in range(2, 241)]
    return min((r * (winograd(*leaf) if mixed else prod(leaf)), d, leaf)
               for d, r in offers for leaf in [tuple((x+d-1)//d for x in size)])


def pieces(size, core, order):
    """Disjoint residual boxes in the three contraction indices."""
    whole = [slice(0, x) for x in size]
    for j in order:
        if core[j] < size[j]:
            whole[j] = slice(core[j], size[j])
            yield tuple(whole)
            whole[j] = slice(0, core[j])


def extent(box):
    return tuple(s.stop-s.start for s in box)


def fit(size, cap, mixed, extended, fixed=None):
    # In a shared aggregate, flipping individual rows changes which input
    # enters the first slot. Permit this only in the mixed circuit.
    def candidate(flip, order):
        core = tuple(map(min, size, cap[::-1] if flip else cap))
        rect = tuple(rectangle(extent(b), mixed, extended)
                     for b in pieces(size, core, order))
        return sum(r[0] for r in rect), flip, order, core, rect

    if fixed is not None:
        return candidate(*fixed)
    flips = (False, True) if mixed else (False,)
    return min(candidate(flip, order) for flip in flips
               for order in permutations(range(3)))


def schedule(name, terms, extended=True, toy=False):
    n, mode = name
    parts, changed, axes, assignment = PLANS[name]
    if sorted(assignment) != list(range(23)) or sorted(axes) != [0, 1, 2]:
        raise ValueError("invalid assignment")
    large_parts = parts

    def lengths(small):
        t = 2 if small else (11 if n == 4096 else 13)
        delta = 1 if n == 4096 else -1
        return tuple(t + delta*int(j in changed) for j in range(9))

    if toy:
        shrink = {1331: 8, 1434: 9, 2028: 4, 2088: 5}
        parts = tuple(tuple(map(shrink.get, p)) for p in parts)
    expected = (25 if n == 4096 else 13) if toy else n
    if any(sum(p) != expected for p in parts):
        raise ValueError("unequal partition totals")
    digits = lengths(toy)
    rows = [tuple(row[j] for j in axes) for row in SUPPORTS[23]]
    by_slot = [None]*23
    extras = []
    for term, slot in zip(terms, assignment, strict=True):
        size = shape(term, parts)
        cap = capacities(rows[slot], digits)
        fixed = None
        if toy:
            big = shape(term, large_parts)
            high = capacities(rows[slot], lengths(False))
            fixed = fit(big, high, mode == "mixed", extended)[1:3]
        _, flip, order, core, rect = fit(size, cap, mode == "mixed", extended, fixed)
        if mode == "bilinear" and flip:
            raise ArithmeticError("a rotation mixed the input slots")
        boxes = list(pieces(size, core, order))
        all_boxes = boxes + [tuple(slice(0, c) for c in core)]
        if sum(prod(extent(b)) for b in all_boxes) != prod(size):
            raise ArithmeticError("invalid covered volume")
        for i, b in enumerate(all_boxes):
            for a in all_boxes[:i]:
                if all(max(x.start,y.start) < min(x.stop,y.stop) for x,y in zip(a,b)):
                    raise ArithmeticError("overlapping boxes")
        extras.extend((extent(b), d, leaf, count)
                      for b, (count, d, leaf) in zip(boxes, rect, strict=True))
        by_slot[slot] = term, size, flip, core, boxes
    return parts, digits, rows, by_slot, Counter(extras)


def centered_batch(inputs, digits, rows):
    """Unbounded integer numerators, using one denominator for all outputs."""
    import numpy as np

    def along(a, j, mat):
        return np.moveaxis(np.tensordot(mat, a, axes=(1, j)), 0, j)

    p, q = [], []
    for t in digits:
        eye = np.eye(t, dtype=object)
        mat = np.vstack([eye, -np.ones((1, t), dtype=object)])
        dual = mat @ ((t+1)*eye - 1)
        if (np.any(mat.sum(0)) or np.any(dual.sum(0)) or
                not np.array_equal(mat.T @ dual, (t+1)*eye)):
            raise ArithmeticError("bad pairing")
        p.append(mat)
        q.append(dual)

    def encode(x, axes, use_dual):
        y = x.reshape(tuple(digits[j] for j in axes))
        for i, j in enumerate(axes):
            y = along(y, i, q[j] if (use_dual >> j) & 1 else p[j])
        return y.transpose(np.argsort(axes)).reshape(
            tuple(t+1 if j in axes else 1 for j, t in enumerate(digits)))

    left, right, outputs = [], [], []
    for (x, y), (a, b, c) in zip(inputs, rows, strict=True):
        left.append(encode(x, bits(a)+bits(b), 0))
        right.append(encode(y, bits(b)+bits(c), b))
        outputs.append(np.zeros(tuple(digits[j]+1 for j in bits(a|c)), dtype=object))

    charged = 0
    for d in certificate(23):
        grid = tuple(1 if d >> j & 1 else t+1 for j,t in enumerate(digits))
        u, v = np.zeros(grid, dtype=object), np.zeros(grid, dtype=object)
        for x, y, (a, b, c) in zip(left, right, rows, strict=True):
            if c & d == d:
                u += x
            if a & d == d:
                v += y
        z = u*v
        charged += z.size
        weight = prod(-(digits[j]+1) for j in bits(d))
        for out, (a, b, c) in zip(outputs, rows, strict=True):
            if b & d == d:
                out += weight*z.sum(axis=tuple(bits(b)))
    if charged != aggregate_cost(digits):
        raise ArithmeticError("wrong grid count")
    denom = prod(t+1 for t in digits)
    result = []
    for out, (a, b, c), (x, y) in zip(outputs, rows, inputs, strict=True):
        labels = bits(a|c)
        for i, j in enumerate(labels):
            out = along(out, i, q[j].T)
        axes = [labels.index(j) for j in bits(a)+bits(c)]
        z = out.transpose(axes).reshape(x.shape[0], y.shape[1])
        if not np.array_equal(z, denom*(x@y)):
            raise ArithmeticError("wrong centered product")
        result.append(z)
    return result, denom


def paired(x, y):
    """Scalar pairing for a rectangular residual."""
    n = x.shape[1]//2
    u, v = x[:, :2*n:2], x[:, 1:2*n:2]
    r, s = y[:2*n:2], y[1:2*n:2]
    z = ((u[:, :, None]+s)*(v[:, :, None]+r)).sum(axis=1)
    z -= (u*v).sum(axis=1)[:, None]
    z -= (r*s).sum(axis=0)
    if x.shape[1] % 2:
        z += x[:, -1:]*y[-1:]
    return z


def fixture(name, terms):
    import numpy as np

    parts, digits, rows, plan, _ = schedule(name, terms, toy=True)
    n, mode = name
    rng = np.random.default_rng(n)
    q = sum(parts[0])
    x, y = rng.integers(-4, 5, size=(2, q, q)).astype(object)
    out = np.zeros_like(x)
    cuts = [np.cumsum((0,)+p) for p in parts]

    def intervals(axis, block, n):
        start, stop = cuts[axis][block:block+2]
        return slice(start, min(stop, start+n))

    def combine(a, slot, factor, height, width):
        z = np.zeros((height, width), dtype=object)
        for ij, weight in factor.items():
            i, j = divmod(ij, 3)
            tile = a[intervals(slot, i, height), intervals(slot+1, j, width)]
            z[:tile.shape[0], :tile.shape[1]] += weight*tile
        return z

    inputs, full = [], []
    for row, (term, size, flip, core, _) in zip(rows, plan, strict=True):
        h, k, w = size
        a, b = combine(x, 0, term[0], h, k), combine(y, 1, term[1], k, w)
        full.append((a, b))
        r, s, t = capacities(row, digits)
        u = np.zeros((r,s), dtype=object)
        v = np.zeros((s,t), dtype=object)
        h, k, w = core
        a, b = a[:h,:k], b[:k,:w]
        if flip:
            h, w, a, b = w, h, b.T, a.T
        u[:h,:k], v[:k,:w] = a,b
        inputs.append((u,v))

    result, denom = centered_batch(inputs, digits, rows)
    for z, (a,b), (term, size, flip, core, boxes) in zip(result, full, plan, strict=True):
        full_product = np.zeros((size[0], size[2]), dtype=object)
        h, _, w = core
        full_product[:h,:w] = (z.T if flip else z)[:h,:w]
        for i, j, k in boxes:
            u, v = a[i,j], b[j,k]
            patch = paired(u,v) if mode == "mixed" else u@v
            full_product[i,k] += denom*patch
        if not np.array_equal(full_product, denom*(a@b)):
            raise ArithmeticError("wrong residual sum")
        for ki, scale in term[2].items():
            k, i = divmod(ki,3)
            tile = out[intervals(0, i, size[0]), intervals(2, k, size[2])]
            tile += scale*full_product[:tile.shape[0],:tile.shape[1]]
    if not np.array_equal(out, denom*(x@y)):
        raise ArithmeticError("bad reassembly")
    print(name, f"toy fixture passed, order {q}, 23 ordered products, {q*q} output entries")


def main():
    terms = outer()
    expected = {(4096, "bilinear"): (9225838848, 9142907328),
                (6144, "bilinear"): (27710322496, 27466896124),
                (6144, "mixed"): (26973401452, 26943149068)}
    for name in PLANS:
        n, mode = name
        baseline = square(n, True, mode == "mixed")[0]
        for extended in (False, True):
            _, digits, _, _, extras = schedule(name, terms, extended)
            main_cost = aggregate_cost(digits)
            residual = sum(k[3]*v for k,v in extras.items())
            print(name, "two or more base levels allowed", extended)
            for (size, d, leaf, cost), copies in sorted(extras.items()):
                print(copies, "x", size, "outer", d, "leaf", leaf, "each", cost)
            total = main_cost + residual
            print(main_cost, "+", residual, "=", total,
                  "vs", baseline, f"reduction {1-total/baseline:.5%}")
            if total != expected[name][extended]:
                raise ArithmeticError("the recorded count changed")
            if total >= baseline:
                raise ArithmeticError("failed to improve the baseline")
        fixture(name, terms)


if __name__ == "__main__":
    main()
