"""Literal support and projection checks for coordinated deletions.

Construct each physical leaf from its individual section columns and
existentially project by OR over every value of each omitted axis. This
uses no canonical completions or multiplicities in the physical count.
"""
from functools import cache
from itertools import product

from centered import bits
import marked_grid as grid
from projected_grid import GRIDS, verify_support


@cache
def addresses(t, marks, special, roots, centers, hybrid=False):
    # Encoding coordinate 0 means the unique available exceptional digit.
    # Other digits are ordinary values 2..t at every label.
    support = set()
    size = 0
    for u, v, w in product(range(t), repeat=3):
        if 0 < u <= marks and 0 < v <= marks:
            if not special or (min(u, v) == 1 and w > 0) or (hybrid and u == v == 1):
                continue
        size += 1
        axes = []
        for digit, root, center in zip((u, v, w), roots, centers, strict=True):
            x = digit+1 if digit else 1-root
            axes.append((x, root) if center else (x,))
        support.update(product(*axes))
    expected = t**3-((2*marks-1)*(t-1) if special else marks**2*t)
    if size != expected-int(hybrid):
        raise ArithmeticError("index capacity")
    return support


def physical(p, t, marks, special, *, rectangular=False, hybrid=False):
    rows, trees, centers = GRIDS[p]
    radix = t+1
    # Bit address sum_j y_j (t+1)^j with y_j in 0..t.
    full = (1 << radix**9)-1
    zero = []
    for j in range(9):
        step = radix**j
        pattern = (1 << step)-1
        for k in range(j+1, 9):
            pattern = sum(pattern << (v*radix**k) for v in range(radix))
        zero.append(pattern)
    def leaf(row, slot):
        mask = full
        for omit, triple in enumerate(row):
            if slot == omit:
                continue
            group = next(c for c in centers if (c & triple).bit_count() >= 2)
            i, j = bits(triple & group)[-2:]
            if hybrid and triple == group:
                i, j = {56: (3, 5), 321: (0, 8), 134: (2, 7)}[group]
                if row == rows[10]:
                    i, j = {56: (3, 4), 321: (0, 8), 134: (1, 7)}[group]
            k, = set(bits(triple)) - {i, j}
            roots = []
            active = []
            for axis in (i, j, k):
                partners = [s for s in range(3) if not centers[s] >> axis & 1]
                roots.append(1-partners.index(omit))
                active.append(slot not in partners)
            live = 0
            count = 1 + (omit == 2) if rectangular else marks
            for x, y, z in addresses(t, count, special, tuple(roots), tuple(active), hybrid):
                live |= ((zero[i] << (x*radix**i)) & (zero[j] << (y*radix**j))
                         & (zero[k] << (z*radix**k)))
            mask &= live
        return mask

    def fold(node, s, kept=None):
        if isinstance(node, int):
            return leaf(rows[node], s), rows[node][s], 0
        (left, a, u), (right, b, v) = (fold(child, s, kept) for child in node)
        both = 0
        if kept is not None:
            both = kept & left & right
            for j in bits(a & b):
                projected = 0
                for digit in range(radix):
                    projected |= both >> (digit*radix**j)
                both = projected & zero[j]
        return left | right, a & b, u+v+both.bit_count()
    kept = full
    for s, tree in enumerate(trees):
        kept &= fold(tree, s)[0]
    return (kept.bit_count(), *(fold(tree, s, kept)[2] for s, tree in enumerate(trees)))


def check():
    counts = physical(14, 4, 2, True, hybrid=True)
    formula = tuple(map(sum, grid.special_coefficients(14, 2, hybrid=True)))
    if counts != formula or grid.hybrid(10)[:2] != (972, 2307821434):
        raise ArithmeticError(("hybrid", counts, formula))
    print("14 4 hybrid", counts, "length ten", grid.hybrid(10))
    for p in (12, 14):
        verify_support(p)
        actual = physical(p, 4, 2, False, rectangular=True)
        expected = tuple(map(sum, grid.special_coefficients(p, 2, rectangular=True)))
        if actual != expected:
            raise ArithmeticError((p, actual, expected))
        print(p, 4, "rectangular", actual)
        for marks in (1, 2):
            t = marks+2
            for special in (True, False):
                counts = physical(p, t, marks, special)
                if special:
                    formula = tuple(map(sum, grid.special_coefficients(p, marks)))
                else:
                    formula = tuple(sum(c*marks**m for (_, m), c in poly.items())
                                    for poly in grid.polynomial(p))
                if counts != formula:
                    raise ArithmeticError((p, t, special, counts, formula))
                print(p, t, "ordinary third" if special else "square", counts)


def check_rectangles():
    """Evaluate both step boundaries using the uncombined map charges."""
    from broad_cover import rectangle_prices
    from cycle_prices import rect_price, rectangular_catalog

    for p in (12, 14):
        seen = set()
        for row in rectangular_catalog(p):
            q, k, r, ab, out, tag = row
            if tag[2] != "inner":
                continue
            _, t, _, j = tag
            seen.add(t)
            if (q, k, j) != (t**3-t, t**3-4*t, 0):
                raise ArithmeticError("incorrect digit capacities")
            _, _, points, left, right, test = grid.rectangular(p, t)
            for n in (15*q, 15*q+1, 16*k, 16*k+1):
                x, y = (n+2)//3, (n+1)//2
                i, h = (x+q-1)//q, (y+k-1)//k
                for mode, point in enumerate(rectangle_prices(i, h)):
                    maps = left*i*h+right*h*i+test*i*i
                    bill = points*point+(2 if mode else 1)*maps
                    if bill != rect_price(mode, row, n):
                        raise ArithmeticError((p, t, n, mode))
        if seen != set(range(4, 43)):
            raise ArithmeticError("missing rectangular option")
    n = 14848
    x, y = 4950, 7424
    grouped = next(row for row in rectangular_catalog(14) if row[-1] == (14, 10, "inner", 0))
    last = next(row for row in rectangular_catalog(1) if row[-1] == ("cycle", 25, 0, 0))
    bill = sum(rect_price(2, row, n) for row in (grouped, last))
    bill += 2*(34*x*y+21*x*x)+9*n*n
    if bill != 4286362711370:
        raise ArithmeticError("order 14848")
    print("78 unequal-capacity records verified, complex order 14848 costs", bill)


if __name__ == "__main__":
    check()
    check_rectangles()
