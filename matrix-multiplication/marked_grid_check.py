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
def addresses(t, marks, special, roots, centers):
    # Encoding coordinate 0 means the unique available exceptional digit.
    # Other digits are ordinary values 2..t at every label.
    support = set()
    size = 0
    for u, v, w in product(range(t), repeat=3):
        if 0 < u <= marks and 0 < v <= marks:
            if not special or (min(u, v) == 1 and w > 0):
                continue
        size += 1
        axes = []
        for digit, root, center in zip((u, v, w), roots, centers, strict=True):
            x = digit+1 if digit else 1-root
            axes.append((x, root) if center else (x,))
        support.update(product(*axes))
    expected = t**3-((2*marks-1)*(t-1) if special else marks**2*t)
    if size != expected:
        raise ArithmeticError("index capacity")
    return support


def physical(p, t, marks, special):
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
            k, = set(bits(triple)) - {i, j}
            roots = []
            active = []
            for axis in (i, j, k):
                partners = [s for s in range(3) if not centers[s] >> axis & 1]
                roots.append(1-partners.index(omit))
                active.append(slot not in partners)
            live = 0
            for x, y, z in addresses(t, marks, special, tuple(roots), tuple(active)):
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
    for p in (12, 14):
        verify_support(p)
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


if __name__ == "__main__":
    check()
