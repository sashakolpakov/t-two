"""Exact dyadic rank-48 gauge and six balanced Gram certificates for tr(ABC)."""
from fractions import Fraction as Q
from math import prod
from collections import Counter
import catalogue
import four_reuse

SOURCE = None
P = (
 ((0,0,-1,0),(1,-1,1,1),(-1,1,1,1),(0,2,0,0)),
 ((0,0,1,1),(0,2,0,2),(0,0,-1,1),(1,0,1,0)),
 ((0,0,1,1),(0,1,0,1),(0,0,-1,1),(1,0,-1,0)),
)
I = tuple(tuple(int(i==j) for j in range(4)) for i in range(4))

def transpose(A):
    return tuple(zip(*A))

def mul(A,B):
    return tuple(tuple(sum(x*y for x,y in zip(a,b)) for b in transpose(B)) for a in A)

def inv(A):
    C = [row+e for row,e in zip(A,I)]
    for k in range(4):
        h = next(i for i in range(k,4) if C[i][k])
        C[k],C[h] = C[h],C[k]
        row = tuple(Q(x,C[k][k]) for x in C[k])
        C = [row if i==k else tuple(u-v*r[k] for u,v in zip(r,row))
             for i,r in enumerate(C)]
    B = tuple(r[4:] for r in C)
    assert mul(A,B)==I and mul(B,A)==I
    return B

def square(row):
    return tuple(row[i:i+4] for i in range(0,16,4))

def flat(A):
    return tuple(v for row in A for v in row)

def energy(row):
    return sum(x*x for x in row)

def trace_rows(source=SOURCE,balance=True):
    if source is None:
        raise ValueError("supply the pinned Lille archive")
    old = four_reuse.aligned(source)
    rows = []
    for s,tape in enumerate(old):
        factors = four_reuse.four_left.vectors(four_reuse.shorten(tape,s))
        left,right = inv(P[s]),P[(s+1)%3]
        rows.append([flat(mul(mul(left,square(v)),right)) for v in factors])
    # Optional per-term powers of two equalize input energies without
    # affecting the represented tensor, J, or coefficient supports.
    if balance:
        for i in range(48):
            x,y,z = (energy(slot[i]) for slot in rows)
            a,b = ({Q(1,2):2,1:2,2:1,4:1,8:Q(1,2)}[u] for u in (x,y))
            for s,v in enumerate((a,b,Q(1,a*b))):
                rows[s][i] = tuple(v*x for x in rows[s][i])
    return tuple(map(tuple,rows))

def kernel_maps(source=SOURCE,balance=True):
    A,B,Z = trace_rows(source,balance)
    C = tuple(tuple(row[4*j+i] for row in Z) for i in range(4) for j in range(4))
    return A,B,C

def check(source=SOURCE):
    for balanced in (False,True):
        F = trace_rows(source,balanced)
        catalogue.verify(4,tuple(zip(*F)))
        weights = [prod(map(energy,term)) for term in zip(*F)]
        assert Counter(weights)=={8:32,16:16}
        print("balanced",balanced,"J",sum(weights))
        print("slot supports",[sum(x!=0 for row in slot for x in row) for slot in F])
        print("squared norms",Counter(tuple(map(energy,t)) for t in zip(*F)))
        print("coefficient magnitudes",Counter(abs(x) for slot in F for row in slot for x in row if x))
        # At each vertex the two weighted Gram matrices equal 128 I.
        # For any real invertible further gauge, use right polar factors.
        # Right orthogonals do not affect J. Diagonalizing the positive
        # factors and varying their powers t gives a sum of nonnegative
        # multiples of exp(c t). Matching Grams make its derivative at 0
        # zero, hence this point is globally minimizing over GL(4,R)^3.
        for slot in F:
            for side in (0,1):
                G = [Q(0)]*16
                for row,w in zip(slot,weights):
                    X = square(row)
                    if side: X = transpose(X)
                    for j,u in enumerate(flat(mul(X,transpose(X)))):
                        G[j] += w*u/energy(row)
                assert G == [128*x for x in flat(I)]
        assert sum(weights)==512
    print("All 4096 tensor entries and all six Grams passed exactly.")

if __name__=="__main__":
    import sys
    check(sys.argv[1])
