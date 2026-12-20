"""Small integer products through the restricted grids and literal transposes."""
from itertools import product
from math import prod
from random import Random

from cycle_eight import ORDER, execute
from paired_six import along
from partial_lanes import CENTERS, PICK, ROWS
import six_panels
from weighted_sections import kernels


def digits(mask):
    return tuple(i for i in range(mask.bit_length()) if mask >> i & 1)


def dense(a, b):
    return [[sum(x*y for x,y in zip(row, col, strict=True))
             for col in zip(*b, strict=True)] for row in a]


def example(t, partial=None):
    """Test each output of six ordinary products or fourteen with a short inner part."""
    use14 = partial is not None
    if use14:
        rows = ROWS
        side, q = t+1, t**3
        width = q+partial*t*t
        weights = [1]*side
    else:
        rows = six_panels.ROWS
        side, q = t+2, t**2
        width = q
        weights, _, bank = kernels(t, unit=True)

    rng = Random(1220+t+width)
    def random_matrix(h, w):
        return [[rng.randrange(-7, 8) for _ in range(w)] for _ in range(h)]

    def maps(r):
        """Read the physical columns directly from the sections of the chosen row."""
        row = rows[r]
        slots = []
        for s in range(3):
            values = []
            for omitted in ORDER[s]:
                labels = sorted(digits(row[omitted]),
                                key=lambda j: int(use14 and omitted == 2 and j != PICK[r]))
                for j in labels:
                    if not use14:
                        key = (*sorted({0,1,2}-{omitted}), s)
                        values.append((j, bank[key]))
                        continue
                    center = next(h for h,mask in enumerate(CENTERS) if mask >> j & 1)
                    partner = 3-center-omitted
                    root = sorted({0,1,2}-{center}).index(partner)
                    # Put the chosen ordinary values first in both input slots.
                    symbols = [*range(2,t+1), 1-root]
                    matrix = [[int(x == a)-int(s == center and x == root) for a in symbols]
                              for x in range(side)]
                    values.append((j, matrix))
            slots.append(values)
        return slots

    def apply(v, axes, transpose=False):
        sizes = [side if transpose else t]*len(axes)
        for index, (_, matrix) in enumerate(axes):
            if transpose:
                matrix = tuple(zip(*matrix, strict=True))
            v = along(v, index, matrix, sizes)
        return v

    leaves = []
    expected = []
    for r in range(len(rows)):
        a, b = random_matrix(q, width), random_matrix(width, q)
        expected.append(dense(a, b))
        slots = maps(r)
        sources = []
        for offset in range(0, width, q):
            left = [a[i][offset+h] if offset+h < width else 0
                    for i,h in product(range(q),repeat=2)]
            right = [b[offset+h][j] if offset+h < width else 0
                     for h,j in product(range(q),repeat=2)]
            sources.append((apply(left, slots[0]), apply(right, slots[1])))
        # The last entry in each leaf is the destination before transposing the test.
        leaves.append((slots, sources, [0]*(side**len(slots[2]))))

    def idx(pt, axes):
        pos = 0
        for j,_ in axes:
            pos = side*pos+pt[j]
        return pos

    count = 0
    missing = 0
    for pt in product(range(side), repeat=9 if use14 else 6):
        x = y = u = v = 0
        targets = []
        for slots, sources, out in leaves:
            a, b, c = (idx(pt, axes) for axes in slots)
            x += sources[0][0][a]
            y += sources[0][1][b]
            if use14:
                u += sources[1][0][a]
                v += sources[1][1][b]
            targets.append((out,c))
        val = x*y
        if use14:
            if u and v:
                val += u*v
                count += 1
            else:
                missing += 1
        val *= prod(weights[z] for z in pt)
        for out,c in targets:
            out[c] += val
    for r, (slots, _, out) in enumerate(leaves):
        if apply(out, slots[2], True) != sum(expected[r], []):
            raise ArithmeticError(("product", t, partial, r))
    if use14 and not (count and missing and count+missing == side**9):
        raise ArithmeticError("incomplete grid")
    print(len(rows), "products of shape", (q,width,q), "verified at every output")


def cut_example():
    # Ordinary physical values 3 and 4 have digit indices 1 and 2.
    t, side = 4, 32
    keep = [v for v in range(side) if v % 16 != 1*t+2]
    rng = Random(2026)
    a,b = [[[rng.randrange(-5,6) for _ in keep] for _ in keep] for _ in range(2)]
    def embed(matrix):
        v = [0]*(side*side)
        for i, row in zip(keep, matrix, strict=True):
            for j,value in zip(keep, row, strict=True):
                v[i*side+j] = value
        return v
    c, scale = execute(t, embed(a), embed(b))
    if scale != 1 or [[c[i*side+j] for j in keep] for i in keep] != dense(a,b):
        raise ArithmeticError("restricted cycle")
    print("restricted cycle verified at every output of order",len(keep))


if __name__ == "__main__":
    cut_example()
    example(2)
    example(2,1)
    example(3,2)
