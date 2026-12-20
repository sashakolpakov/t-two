"""Exact small integer fixtures for two ways to pack a square matrix product.

Run python3 packed_products.py to use projected_grid.execute. Pass --dense
to test just the outer formulas, replacing the grid by independent products.
The last axis stores one real component or two Gaussian integer components.
All test arithmetic uses Python integers. The fixtures measure no timings.
"""

import argparse
from itertools import product

import numpy as np


# Hopcroft and Kerr (1971) via https://fmm.univ-lille.fr/2x3x3.html
# The compressed 2x3x3_tensor.mpl.bz2 has SHA-256
# 1fbe8a519dc73e6a7b8861caac79f19c8ddfc766c39b8ba3357760e9e385b395.
# Each tuple gives the signed one-based row-major positions of nonzeros.
# Rotate the catalogue factors to C,A,B for tr(CAB), in catalogue term order.
HK = (
    ((1, 2), (4,), (1, -3, -4)),
    ((3, 4), (2,), (-2, 5, -6)),
    ((5,), (3,), (-3, -8, 9)),
    ((6,), (6,), (-6, -7, 9)),
    ((1, 3), (1, 2), (2,)),
    ((1, 2, 5, 6), (1, 3), (3,)),
    ((1,), (1, -4), (1, -2, -7)),
    ((1, -4), (2, 4), (-2, 4)),
    ((2, 4), (4, 5), (4,)),
    ((4,), (2, -5), (4, -5, 8)),
    ((3, 4, 5, 6), (5, 6), (6,)),
    ((1, 2, 6), (1, 3, -4), (-3, 7)),
    ((3, 4, 5), (2, -5, -6), (6, -8)),
    ((3, 5), (2, 3, -5, -6), (8,)),
    ((2, 6), (-1, -3, 4, 6), (7,)),
)


def _decode_forms():
    # The B position (j,i) tests output block (i,j).
    for i, j in product(range(3), repeat=2):
        yield tuple(k if z > 0 else -k for k, (_, _, w) in enumerate(HK, 1)
                    for z in w if abs(z) == 3*j+i+1)


DECODE = tuple(_decode_forms())


def verify_hk():
    """Verify all 6*6*9 tensor coefficients and the three charged maps."""
    tensor = np.zeros((6, 6, 9), dtype=object)
    for u, v, w in HK:
        for i, j, k in product(u, v, w):
            tensor[abs(i)-1, abs(j)-1, abs(k)-1] += 1 if i*j*k > 0 else -1
    for i, j, k in np.ndindex(tensor.shape):
        target = int(i % 2 == j // 3 and j % 3 == k // 3 and k % 3 == i // 2)
        if tensor[i, j, k] != target:
            raise ArithmeticError(f"Hopcroft-Kerr coefficient {(i, j, k)}")
    left, right, _ = zip(*HK)
    costs = tuple(sum(len(row)-1 for row in slot) for slot in (left, right, DECODE))
    if len(HK) != 15 or costs != (17, 17, 21):
        raise ArithmeticError(f"Hopcroft-Kerr map counts {costs}")
    return costs


def _classical(x, y):
    """Direct real or four-real-product complex multiplication, also batched."""
    a, c = x[..., 0], y[..., 0]
    if x.shape[-1] == 1:
        return (a @ c)[..., None]
    b, d = x[..., 1], y[..., 1]
    return np.stack((a @ c - b @ d, a @ d + b @ c), axis=-1)


def _dense(t, x, y):
    return _classical(x, y)


def _pad(x, rows, cols):
    return np.pad(x, ((0, rows-x.shape[0]), (0, cols-x.shape[1]), (0, 0)))


def _batch(t, pairs, execute):
    """Pad all three dimensions separately, preserving the block order."""
    p = len(pairs)
    rows, inner, width = pairs[0][0].shape
    cols = pairs[0][1].shape[1]
    q = t**3
    r, s, c = (q*((u+q-1)//q) for u in (rows, inner, cols))
    x = np.stack([_pad(a, r, s) for a, _ in pairs])
    y = np.stack([_pad(b, s, c) for _, b in pairs])
    z = execute(t, x, y)
    if z.shape != (p, r, c, width) or z.dtype != object:
        raise ArithmeticError("unexpected grid result")
    return z[:, :rows, :cols]


def _blocks(a, rows, cols):
    return [part for row in np.split(a, rows) for part in np.split(row, cols, axis=1)]


def _assemble(parts, cols):
    return np.concatenate([np.concatenate(parts[i:i+cols], axis=1)
                           for i in range(0, len(parts), cols)])


def _winograd_pairs(left, right):
    # Four additions on each input.
    a, b, c, d = _blocks(left, 2, 2)
    e, f, g, h = _blocks(right, 2, 2)
    s1, t1 = c+d, f-e
    s2, t2 = s1-a, h-t1
    return [(a, e), (b, g), (b-s2, h), (d, t2-g), (s1, t1), (s2, t2), (a-c, h-f)]


def _winograd_output(p):
    # Seven additions on the output.
    u = p[0]+p[5]
    v, w = u+p[6], u+p[4]
    return _assemble((p[0]+p[1], w+p[2], v-p[3], v+p[4]), 2)


def verify_winograd():
    """Exercise all 64 coefficients of the seven-product base case."""
    basis = np.eye(4, dtype=object).reshape(4, 2, 2, 1)
    for x, y in product(basis, repeat=2):
        terms = [_classical(a, b) for a, b in _winograd_pairs(x, y)]
        np.testing.assert_array_equal(_winograd_output(terms), _classical(x, y))


def packed_3m(left, right, t, p, execute):
    """Use six or seven Winograd terms from each of AC and BD in one grid."""
    if p not in (12, 14) or left.shape[-1] != 2:
        raise ValueError("expected a 12- or 14-product complex fixture")
    n = left.shape[0]
    m = n + n % 2
    a, b = left[..., :1], left[..., 1:]
    c, d = right[..., :1], right[..., 1:]
    sets = [_winograd_pairs(_pad(x, m, m), _pad(y, m, m)) for x, y in ((a, c), (b, d))]
    h = p//2
    terms = _batch(t, sets[0][:h]+sets[1][:h], execute)
    products = []
    for j, pairs in enumerate(sets):
        row = list(terms[j*h:(j+1)*h])
        row.extend(_classical(x, y) for x, y in pairs[h:])
        products.append(_winograd_output(row)[:n, :n])
    ac, bd = products
    third = _classical(a+b, c+d)
    return np.concatenate((ac-bd, third-ac-bd), axis=-1)


def _linear(blocks, form):
    i, *rest = form
    value = blocks[abs(i)-1]
    if i < 0:
        value = -value
    for j in rest:
        value = value + blocks[j-1] if j > 0 else value - blocks[-j-1]
    return value


def _last_product(a, b):
    """One x-square plus four h-squares and x² additions for h=ceil(x/2)."""
    x, y, _ = a.shape
    h = (x+1)//2
    if not x <= y <= x+h:
        raise ValueError("incompatible rectangular tail")
    main = _classical(a[:, :x], b[:x])
    u = _blocks(_pad(a[:, x:], 2*h, h), 2, 1)
    v = _blocks(_pad(b[x:], h, 2*h), 1, 2)
    extra = _assemble([_classical(i, j) for i, j in product(u, v)], 2)
    return main + extra[:x, :x]


def packed_hk(left, right, t, p, execute):
    """Rotate the 15-product formula, then pack the first twelve or fourteen terms."""
    n = left.shape[0]
    x, y = (n+2)//3, (n+1)//2
    a = _blocks(_pad(left, 3*x, 2*y), 3, 2)
    b = _blocks(_pad(right, 2*y, 3*x), 2, 3)
    pairs = [(_linear(a, u), _linear(b, v)) for u, v, _ in HK]
    terms = list(_batch(t, pairs[:p], execute))
    terms.extend(_last_product(*pair) for pair in pairs[p:])
    return _assemble([_linear(terms, form) for form in DECODE], 3)[:n, :n]


def fixtures(execute):
    verify_winograd()
    print("Winograd, all 64 coefficients exact")
    print("Hopcroft-Kerr, all 324 coefficients exact, block sums", verify_hk())
    for t, n, width in ((2, 7, 2), (2, 15, 2), (2, 16, 2), (2, 17, 1), (2, 25, 2)):
        rng = np.random.default_rng(4419+n)
        x, y = rng.integers(-5, 6, (2, n, n, width)).astype(object)
        expected = _classical(x, y)
        for p in (12, 14):
            np.testing.assert_array_equal(packed_hk(x, y, t, p, execute), expected)
            if width == 2:
                np.testing.assert_array_equal(packed_3m(x, y, t, p, execute), expected)
        print(f"t={t}, n={n}, width={width}, all outputs exact")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", action="store_true", help="check outer identities only")
    if parser.parse_args().dense:
        print("Independent dense products in place of the grid")
        fixtures(_dense)
    else:
        from projected_grid import execute
        fixtures(execute)
