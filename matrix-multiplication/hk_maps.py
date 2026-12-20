"""A shortest pair of encoders for the fixed signed Hopcroft–Kerr terms."""
from itertools import product
from weighted_lita import Tape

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

INPUTS = 22
OUTPUT = 21


def encoders():
    left, right = Tape(6), Tape(6)
    a,b,c,d,e,f = range(1,7)
    add = left.add
    ab,cd = add(a,b),add(c,d)
    abf,cde = add(ab,f),add(cd,e)
    left.outputs = (ab,cd,e,f,add(a,c),add(abf,e),a,add(a,-d),add(b,d),d,
                    add(cde,f),abf,cde,add(c,e),add(b,f))
    add = right.add
    ac,be = add(a,c),add(b,-e)
    acd,bef = add(ac,-d),add(be,-f)
    right.outputs = (d,b,c,f,add(a,b),ac,add(a,-d),add(b,d),add(d,e),be,
                     add(e,f),acd,bef,add(bef,c),add(-acd,f))
    return left,right


def verify():
    def unit(k):
        return [int(i==k) for i in range(6)]

    for slot,t in enumerate(encoders()):
        basis = [t.apply(unit(i)) for i in range(6)]
        forms = [row[slot] for row in HK]
        if len(t.gates) != 11 or sum(len(v)>1 for v in forms) != 11:
            raise ArithmeticError("wrong encoder cost")
        if len({tuple(abs(x) for x in v) for v in forms}) != len(forms):
            raise ArithmeticError("coincident directions")
        for j, form in enumerate(forms):
            for k in range(1,7):
                if basis[k-1][j] != int(k in form)-int(-k in form):
                    raise ArithmeticError(("wrong signed form", slot, j, k))

    for i,j,k in product(range(6),range(6),range(9)):
        def entry(p, v):
            return int(p+1 in v)-int(-p-1 in v)
        got = sum(entry(i,u)*entry(j,v)*entry(k,z) for u,v,z in HK)
        if got != int(i%2 == j//3 and j%3 == k//3 and k%3 == i//2):
            raise ArithmeticError(("template",i,j,k))
    if INPUTS != 22 or sum(len(z) for u,v,z in HK)-9 != OUTPUT:
        raise ArithmeticError("rectangular price")
    print("Verified 324 coefficients and 11+11 encoder additions.")


if __name__ == "__main__":
    verify()
