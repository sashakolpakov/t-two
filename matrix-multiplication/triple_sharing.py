"""A change of representatives aligning all 48 left factors in 16 triples.

Use --source PATH to check against the local copy of the pinned Lille tensor.
All coefficients are integers or Fractions.
"""
from fractions import Fraction

# alpha A_i + beta A_j = A_k after the 328-operation change of basis.
# Multiply the corresponding right factors by reciprocal coefficients.
HALF = Fraction(1, 2)
RELATIONS = (
    (0, 25, 27, -HALF, -1), (1, 30, 39, -1, 1),
    (2, 42, 14, -1, HALF), (3, 13, 29, -1, -1),
    (4, 24, 32, -HALF, -1), (5, 17, 18, 1, 1),
    (6, 47, 38, 1, -2), (7, 21, 35, 1, 1),
    (8, 23, 28, -1, 1), (9, 12, 43, 1, 1),
    (10, 31, 19, -1, 2), (11, 15, 40, -1, -1),
    (16, 26, 46, -1, 1), (20, 33, 41, -1, 1),
    (22, 36, 37, -1, -1), (34, 44, 45, 1, 1),
)
EXTRA = 2*sum(abs(x) != 1 for *_, a, b in RELATIONS for x in (a, b))


def adjusted(source):
    import catalogue
    from four_maps import REWEIGHTED, check, circuit, reweight, share
    from tile_basis import sparse_outer

    initial = sparse_outer(catalogue.load_scheme(4, source))
    plans = [share(slot) for slot in zip(*initial, strict=True)]
    reweight(plans)
    check(plans, initial, REWEIGHTED)
    slots = []
    for plan in plans:
        tape = circuit(*plan)
        columns = [tape.apply([int(i == j) for j in range(16)]) for i in range(16)]
        slots.append(list(zip(*columns, strict=True)))
    if EXTRA != 10 or sorted(x for row in RELATIONS for x in row[:3]) != list(range(48)):
        raise ArithmeticError("not a partition at the indicated cost")
    left, right, _ = slots
    for i, j, k, a, b in RELATIONS:
        for r, u in ((i, a), (j, b)):
            left[r] = tuple(x*u for x in left[r])
            right[r] = tuple(x*Fraction(1, u) for x in right[r])
        if tuple(x+y for x, y in zip(left[i], left[j], strict=True)) != left[k]:
            raise ArithmeticError((i, j, k))
    catalogue.verify(4, list(zip(*slots, strict=True)))
    print("16 rational relations and all 4096 adjusted tensor coefficients verified")
    return left


def check_encoding(left):
    """Check one complete small grid in each of the two groups of triples.

    Evaluate the centered sections on all physical addresses for t=2.
    Apply independent external and internal order-two maps on a separate axis.
    """
    from itertools import product
    from random import Random
    from transported import coefficients
    from centered import bits
    from projected_grid import GRIDS, verify_support

    rng = Random(20261220)
    rows, _, centers = GRIDS[14]
    verify_support(14)
    coefficients()
    # The outer linear forms act on independent matrix positions.
    raw = [[rng.randrange(-9, 10) for _ in range(16)] for _ in range(4*64)]
    def form(r, b, pos):
        value = 65536*sum(x*y for x,y in zip(left[r], raw[b*64+pos], strict=True))
        if int(value) != value:
            raise ArithmeticError('test denominator')
        return int(value)

    def ext(x):
        a, b, c, d = x
        return a, b, d, c+d

    def inner(x):
        a, b, d, s = x
        u = s-a
        return a, b, b-u, d, s, u, d-u

    # Apply any fixed linear seven-output split to the last two triples.
    # Here we use the usual Winograd left map in row-major order.
    def split(x):
        return inner(ext(x))

    start = [[tuple(form(r, b, pos) for b in range(4)) for pos in range(64)]
             for r in range(48)]
    # Each leaf reads row and inner digits in these fixed positions.
    channels = []
    for row in rows:
        axes = bits(row[1])+bits(row[2])
        matrices = []
        for j in axes:
            partners = [s for s, c in enumerate(centers) if not (c >> j & 1)]
            omit = 1 if row[1] >> j & 1 else 2
            root = 1-partners.index(omit)
            digits = (1-root, 2)
            matrices.append((j, tuple(tuple(int(d == v)-int(v == root and 0 not in partners)
                                             for d in digits) for v in range(3))))
        channels.append(matrices)
    # Encode all rows in digit order by an explicit sequence of small maps.
    for big in (False, True):
        tables = []
        for s in range(3):
            if big:
                data = [[ext(v) for v in start[row[s]]] for row in RELATIONS[:14]]
            else:
                data = [[(split(v)[bit],) for v in start[row[s]]]
                        for row in RELATIONS[14:] for bit in range(7)]
            leaves = []
            for matrices, values in zip(channels, data, strict=True):
                for axis, (_, matrix) in enumerate(matrices):
                    stride = 2**(5-axis)
                    current = []
                    for base in range(0, len(values), 2*stride):
                        for a,b in matrix:
                            for j in range(base, base+stride):
                                current.append(tuple(a*x+b*y for x,y in
                                                     zip(values[j],values[j+stride],strict=True)))
                    values = current
                leaves.append(values)
            tables.append(leaves)
        tested = 0
        for address in product(range(3), repeat=9):
            pos = [sum(address[j]*3**(5-r) for r,(j,_) in enumerate(matrices))
                   for matrices in channels]
            outputs = []
            for leaves in tables:
                entries = [leaf[k] for leaf,k in zip(leaves,pos, strict=True)]
                output = tuple(map(sum,zip(*entries,strict=True)))
                outputs.append(inner(output) if big else output)
            if any(a+b != c for a,b,c in zip(*outputs,strict=True)):
                raise ArithmeticError("pointwise left dependency lost")
            tested += 1
        print("shared input check at", tested, "addresses, large group", big)


def verify_borders():
    """Reconstruct both full charges directly from untransported coefficients."""
    from cycle_eight import cost
    from live_fibres import revised

    r, l, m, z = revised(14, 8)
    points, left, right, test = cost(16)
    for k, w, expected in ((6, 2, 17964927418538), (8, 1, 13302503873374)):
        def point(i, j, h):
            real = (2*j-1)*i*h
            if w == 1:
                return real
            return 3*real+i*j+j*h+2*i*h

        s = 4*1024*k
        n = s+512
        # Charge three right and test maps, two left maps and one pointwise sum.
        data = w*k*k*(2*l+r+3*m+3*z)
        small = 3*r*point(k, k, k)+data
        # External changes for 3 slots times 3 grids, on the original inputs.
        # Internal order-two maps for all 3 grids, at their r retained points.
        large = (21*r*point(k, k, k)+4*data
                 + w*k*k*(9*14*512**2+36*r))
        core = (large+small+338*w*(s//4)**2+90*w*(s//8)**2
                + 9*(w-1)*s*s)
        pieces = []
        for x, y, u in ((n, 512, n), (512, s, n), (s, s, 512)):
            i, j, h = x//512, y//512, u//512
            maps = w*(left*i*j+right*j*h+test*i*h)
            conversion = 3*(w-1)*(x*y+y*u+x*u)
            pieces.append(points*point(i, j, h)+maps+conversion)
        total = core+sum(pieces)+w*n*n
        if total != expected:
            raise ArithmeticError((n, total))
        print("order", n, "core", core, "rim pieces", pieces, "final", total)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="pinned 4x4x4_tensor.mpl.bz2 from Lille")
    check_encoding(adjusted(parser.parse_args().source))
    verify_borders()
