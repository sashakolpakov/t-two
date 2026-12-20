"""Align 42 of the 93 Lille terms by three changes of two rank-one summands.

These checks use only integers and the pinned source from catalogue.py.
"""
import argparse

from practical_bases import LILLE

# A_i + b A_j = c A_k, in the original zero-based Maple numbering.
TRIPLES = (
    (0, 59, 66, -1, 1), (1, 57, 85, 1, -1),
    (2, 31, 74, 1, -1), (7, 62, 80, 1, 1),
    (10, 33, 40, 1, 1), (11, 68, 89, 1, 1),
    (15, 25, 55, -1, 1), (28, 47, 53, 1, -1),
    (30, 49, 50, -1, 1), (32, 39, 54, -1, -1),
    (38, 43, 45, -1, -1), (44, 71, 83, -1, -1),
    (58, 70, 82, 1, 1), (88, 90, 92, 1, 1),
)
RANK, SUMS, SCALES = LILLE[5]
EXTRA = 6
MAPS = SUMS + SCALES + EXTRA


def signed(row, sign):
    return tuple(sign*x for x in row)


def add(a, b, sign=1):
    return tuple(x+sign*y for x, y in zip(a, b, strict=True))


def check(source):
    import catalogue
    raw = catalogue.load_scheme(5, source)
    catalogue.verify(5, raw)
    a, b, c = map(list, zip(*raw, strict=True))
    # Two forward maps and one transpose. Every output column is nonzero.
    if not all(any(column) for column in zip(*c, strict=True)):
        raise ArithmeticError("unused output")
    sums = sum(bool(x) for term in raw for row in term for x in row) - 2*RANK - 25
    scales = sum(abs(x) not in (0, 1) for term in raw for row in term for x in row)
    if (len(raw), sums, scales) != (RANK, SUMS, SCALES) or MAPS != 1055:
        raise ArithmeticError("original cost")
    if b[55] != signed(b[61], -1) or b[61] != b[85] or c[62] != c[86]:
        raise ArithmeticError("missing shared factors")
    # In execution the two new C additions act in transpose on product values.
    a[55] = add(a[55], a[61], -1)
    a[85] = add(a[85], a[61], -1)
    c[61] = add(add(c[61], c[85]), c[55], -1)
    a[62] = add(a[62], a[86])
    b[86] = add(b[86], b[62], -1)
    catalogue.verify(5, list(zip(a, b, c, strict=True)))
    used = set()
    for i, j, k, x, y in TRIPLES:
        if abs(x) != 1 or abs(y) != 1:
            raise ArithmeticError("paid scaling")
        for index, sign in ((j, x), (k, y)):
            a[index] = signed(a[index], sign)
            b[index] = signed(b[index], sign)
        if add(a[i], a[j]) != a[k]:
            raise ArithmeticError((i, j, k))
        used.update((i, j, k))
    if len(TRIPLES) != 14 or len(used) != 42:
        raise ArithmeticError("overlap")
    catalogue.verify(5, list(zip(a, b, c, strict=True)))
    print("All 15625 coefficients verified before changes, after six additions and after signs")
    print("14 disjoint aligned triples,", RANK-len(used), "remaining terms,", MAPS, "map operations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="pinned compressed order-five Lille tensor")
    check(parser.parse_args().source)
