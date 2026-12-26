"""Check the path packing, operation counts and squared coefficient costs in harmonic.tex."""
import csv
from fractions import Fraction
from itertools import combinations_with_replacement, product
from math import prod
import sys

import structured_metal as sm
from structured_cubes import cubes, pack_gates
import triangle


def path_optimum(rows):
    """Independent DP. State is the set of columns used at the previous adjacent pair."""
    scores = {0:0}
    for a,b in zip(rows,rows[1:]):
        common = a & b
        next_scores = {}
        used = common
        while True:
            if used.bit_count()%2 == 0:
                best = max(cost for prev,cost in scores.items() if prev & used == 0)
                next_scores[used] = best + used.bit_count()//2
            if not used:
                break
            used = (used-1) & common
        scores = next_scores
    return max(scores.values())


def price(gates,scales=None):
    phi = Fraction(0)
    adds = 0
    outputs = set()
    for i,term in enumerate(gates):
        scale = Fraction(1) if scales is None else Fraction(scales[i])
        phi += prod(sum((scale*c)**2 for c in form.values()) for form in term)
        adds += sum(map(len,term))-2
        outputs.update(term[2])
    return adds-len(outputs),phi


def masked(n,kind):
    rows = [sum(1<<j for j in range(n) if kind=="general" or
                (kind=="upper" and j>=h) or (kind=="tridiagonal" and abs(j-h)<=1))
            for h in range(n)]
    paths = {(i,h,j) for i,h,j in product(range(n),repeat=3)
             if abs(i-h)<=1 and rows[h] & (1<<j)}
    if kind=="tridiagonal":
        tiles = [((s,s+1),)*3 for s in range(0,n-1,2)]
        expected = 9*n-10, n//2
    elif kind=="upper":
        tiles = list(cubes(n,True))
        expected = (n+1)*(3*n-2)//2, ((n+1)//2)*((n+1)//2-1)//2
    else:
        tiles = list(cubes(n,False))
        expected = n*(3*n-2), (n//2)**2
    N,m = expected
    assert (len(paths),len(tiles)) == expected and path_optimum(rows)==m
    gates = list(pack_gates(paths,tiles))
    sm.check_gates(gates,None,paths)
    d = len({(i,j) for i,_,j in paths})
    assert len(gates)==N-m and price(gates)==(N-d+14*m,N+24*m)
    return ("tridiagonal",kind,n,"signed",N,N-m,N-d+14*m,N+24*m,N+Fraction(128*m,9))


def rows():
    assert triangle.check() == Fraction(254,9)
    # Nested families reduce by a column permutation to nonincreasing prefix lengths.
    for n in range(2,7):
        for lengths in combinations_with_replacement(range(n+1),n):
            masks = [(1<<d)-1 for d in reversed(lengths)]
            assert path_optimum(masks)==sum(x.bit_count()//2 for x in masks[1::2])
    for label,circuit,scales,bill in zip(("tetrahedron","BILR"),sm.dense_circuits(),
                                      ([1]+[.5]*24,None),((382,108),(92,201)),strict=True):
        sm.check_gates(circuit,scales,sm.support(3,dense_left=True))
        assert price(circuit,scales)==bill
        yield ("general","general",3,label,27,len(circuit),*bill,"")
    for n,kind in product(range(3,10),("general","upper","tridiagonal")):
        yield masked(n,kind)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(("left","right","outer","circuit","paths","products","block_additions",
                     "phi","phi_min_same_disjoint_cubes"))
    writer.writerows(rows())
