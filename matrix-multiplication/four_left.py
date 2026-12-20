"""Defer one form in each chosen triple before extracting repeated sums.

The 48 terms keep their original order. The same aligned scheme applies
both to shared grids and independent children.
"""
from fractions import Fraction

import catalogue
import four_maps
import four_right
import triple_sharing
from tile_basis import sparse_outer

# For x+y=z choose which of x,y,z to recover. 3 keeps all three rows.
DROP = (0,2,2,1,1,2,1,1,0,2,1,3,0,1,2,0)
LEFT = 85
RIGHT_EXTRA = 5
RIGHT = 78
TEST = 76
MAPS = LEFT + RIGHT + RIGHT_EXTRA + TEST + 48 - 16


def vectors(tape):
    columns = [tape.apply([int(i==j) for i in range(16)]) for j in range(16)]
    return list(zip(*columns, strict=True))


def left_map(rows):
    pending = []
    inputs = list(rows)
    for (i,j,k,_,_), choice in zip(triple_sharing.RELATIONS, DROP, strict=True):
        if choice == 3:
            continue
        indices = (i,j,k)
        coeff = (1,1,-1)
        h = indices[choice]
        pending.append((h, [(-coeff[choice]*coeff[a], indices[a])
                            for a in range(3) if a != choice]))
        inputs[h] = None
    t = four_maps.circuit(*four_maps.share([v for v in inputs if v is not None]))
    ready = iter(t.outputs)
    out = [next(ready) if v is not None else None for v in inputs]
    for h,parents in pending:
        out[h] = t.add(*(sign*out[pos] for sign,pos in parents))
    t.outputs = out
    if (len(t.gates),t.scales) != (LEFT,16) or vectors(t) != rows:
        raise ArithmeticError("incorrect aligned left map")
    return t


def verify(source):
    raw = sparse_outer(catalogue.load_scheme(4,source))
    plans = [four_maps.share(slot) for slot in zip(*raw,strict=True)]
    four_maps.reweight(plans)
    old = [four_maps.circuit(*p) for p in plans]
    if [len(t.gates) for t in old] != [124,85,87]:
        raise ArithmeticError("incorrect reference")
    left, right, test = map(vectors,old)
    for i,j,k,a,b in triple_sharing.RELATIONS:
        for pos,u in ((i,a),(j,b)):
            left[pos] = tuple(u*v for v in left[pos])
            right[pos] = tuple(Fraction(v,u) for v in right[pos])
        if tuple(v+w for v,w in zip(left[i],left[j],strict=True)) != left[k]:
            raise ArithmeticError("incorrect triple")
    L = left_map(left)
    R,T = [four_right.shorten(old[i],i) for i in (1,2)]
    if (len(R.gates),len(T.gates)) != (RIGHT,TEST):
        raise ArithmeticError("incorrect partner charge")
    for i,j,k,a,b in triple_sharing.RELATIONS:
        for pos,u in ((i,a),(j,b)):
            R.outputs[pos] = R.scale(R.outputs[pos],Fraction(1,u))
    if vectors(R) != right or vectors(T) != test:
        raise ArithmeticError("incorrect partners")
    actual = list(zip(vectors(L),vectors(R),vectors(T),strict=True))
    catalogue.verify(4,actual)
    for k in range(48):
        if list(T.transpose([int(i == k) for i in range(48)])) != list(test[k]):
            raise ArithmeticError("test transpose")
    if len(L.gates)+len(R.gates)+len(T.gates)+32 != MAPS:
        raise ArithmeticError("incorrect rank-48 bill")
    triple_sharing.check_encoding(vectors(L))
    print("Verified all coefficients, all 16 triples and test transpose.")
    print("Forward charges",len(L.gates),len(R.gates),len(T.gates),"total",MAPS)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",required=True,help="local pinned Lille archive")
    verify(parser.parse_args().source)
