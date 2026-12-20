"""Shear the two middle terms of each ordinary LITA path.

In path order the terms are (-C,E,h3), (C,p,X), (Z,p,-A), (h0,B,A).
The middle terms share p. Replacing X by X-A and Z by Z-C introduces
opposite copies of C tensor p tensor A. This is a determinant-one
change of basis on the two columns, with the inverse transpose on the
other side. All three signed common wires of the path survive.

Run python3 -B -S path_shear.py to check all 28 bases offline.
"""
from functools import reduce
from itertools import combinations, islice, permutations, zip_longest
from math import comb

import transported_maps
from practical_bases import LITA


def _half(n):
    if n not in LITA:
        raise ValueError("expected an even LITA order from 10 through 64")
    return n // 2


def saving(n):
    """Forward additions saved across all three slots, relative to transported_maps."""
    # An unordered pair needs four additions for X', Z' instead of seven.
    # The pair {0,1} has only the reverse direction and saves two.
    return 9 * comb(_half(n), 2) - 3


def paths(n):
    """Number of disjoint four-term paths, hence repeated wires in each slot."""
    d = _half(n)
    return 3 * (d * (d - 1) - 1)


def ordinary(d, slot, tape, g, y, shifted, cols, *, complete=False, diagonal=None):
    """Optionally keep every path or reuse the known sums Y1(i,i)+g."""
    add, total = tape.add, tape.total
    u = diagonal if diagonal is not None else [add(y[1, i, i], g) for i in range(d)]

    def cycle(*triple):
        for k in range(3):
            yield triple[(slot + k) % 3]

    for pair in combinations(range(d), 2):
        forms = {}
        for i, j in permutations(pair):
            a, b, c, f = (y[z, i, j] for z in range(4))
            forms[i, j] = add(a, c), add(a, b), add(c, f), add(b, f)
        for i, j in permutations(pair):
            A, B, C, E = forms[i, j]

            def double(b):
                return total((tape.scale(y[b, j, i], 2), -shifted[b, j], -cols[b, i]))

            yield from cycle(-C, E, double(3))
            if complete or (i, j) != (0, 1):
                p = total((y[1, i, j], y[2, j, i], -g))
                yield from cycle(C, p, add(forms[j, i][3], u[i]))
            yield from cycle(A, double(0), B)
            if complete or (i, j) != (0, 1):
                yield from cycle(-A, add(forms[j, i][1], u[j]), p)


class _Form(dict):
    """Sparse integer coefficients and a signed wire number within a slot."""
    __slots__ = ("wire",)

    def __init__(self, terms, wire=0):
        super().__init__(terms)
        self.wire = wire

    def __neg__(self):
        return _Form({k: -v for k, v in self.items()}, -self.wire)

    def __add__(self, other):
        z = _Form(self)
        for k, v in other.items():
            z[k] = z.get(k, 0) + v
            if not z[k]:
                del z[k]
        return z


class _Variables:
    """Independent adjusted entries and margins, generated on demand."""
    def __init__(self, name):
        self.name = name

    def __getitem__(self, index):
        return _Form({(self.name, index): 1})


class _Tape:
    """Number each gate while retaining only the forms still in use."""
    def __init__(self):
        self.adds = self.scales = 0

    def add(self, a, b):
        self.adds += 1
        z = a + b
        z.wire = self.adds + self.scales
        return z

    def total(self, terms):
        return reduce(self.add, terms)

    def scale(self, a, c):
        if c != 2:
            raise ArithmeticError("unexpected ordinary scaling")
        self.scales += 1
        return _Form({k: c*v for k, v in a.items()}, self.adds + self.scales)


def _stream(d, generate):
    args = _Form({"g": 1}), _Variables("Y"), _Variables("R"), _Variables("L")
    tapes = [_Tape() for _ in range(3)]
    axes = [generate(d, s, tape, *args) for s, tape in enumerate(tapes)]

    def triples():
        for term in zip_longest(*axes):
            if None in term:
                raise ArithmeticError("mismatched slot lengths")
            yield term

    return triples(), tapes


def _check_path(old, new, k):
    # Each of the four original triples was emitted in three cyclic rotations.
    l = (k + 1) % 3
    positions = (k, 3+k, 9+l, 6+l)
    a, b, c = ((s-k) % 3 for s in range(3))
    before, after = ([row[i] for i in positions] for row in (old, new))
    for path in (before, after):
        for i, (s, sign) in enumerate(((a, -1), (b, 1), (c, -1))):
            x, y = path[i][s], path[i+1][s]
            if not x.wire or x.wire != sign * y.wire or x != (y if sign == 1 else -y):
                raise ArithmeticError("missing signed path wire")

    # Verify the two cancelling updates symbolically, including every unchanged
    # factor. Their common slot b is the same wire by the preceding check.
    expected = [list(triple) for triple in before]
    expected[1][c] = before[1][c] + before[2][c]
    expected[2][a] = before[2][a] + (-before[1][a])
    if after != list(map(tuple, expected)):
        raise ArithmeticError("incorrect path shear")


def check(n):
    """Compare both ordinary streams per directed pair, without building a tensor."""
    d = _half(n)
    old, old_tapes = _stream(d, transported_maps.ordinary)
    new, new_tapes = _stream(d, ordinary)
    count = 0
    for pair in combinations(range(d), 2):
        for direction in permutations(pair):
            size = 6 if direction == (0, 1) else 12
            x, y = list(islice(old, size)), list(islice(new, size))
            if len(x) != size or len(y) != size:
                raise ArithmeticError("short ordinary stream")
            if size == 6:
                if x != y:
                    raise ArithmeticError("changed exceptional direction")
                continue
            for k in range(3):
                _check_path(x, y, k)
                count += 1
    if next(old, None) or next(new, None) or count != paths(n):
        raise ArithmeticError("ordinary term or path count")
    adds, scales = transported_maps.stages(n)["ordinary"]
    for tapes, target in ((old_tapes, adds), (new_tapes, adds - saving(n))):
        if any(3*t.adds != target or 3*t.scales != scales for t in tapes):
            raise ArithmeticError("ordinary gate count")


if __name__ == "__main__":
    for n in LITA:
        check(n)
        print(n, paths(n), "paths,", saving(n), "additions saved")
