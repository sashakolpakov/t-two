"""Rational checks for the working note on continuous families of products.

Only the constructive part is tested here. No search, rounding, GPU or packages.
"""
from fractions import Fraction as Q
from collections import defaultdict
from itertools import combinations, permutations, product
from math import ceil, prod
import json


def matrix(n, entries):
    a = [[0]*n for _ in range(n)]
    for i, j, v in entries:
        a[i][j] += v
    return a


def add(a, b, coeff=1):
    return [[x+coeff*y for x, y in zip(u, v)] for u, v in zip(a, b)]


def mul(a, b):
    return [[sum(x*y for x, y in zip(u, v)) for v in zip(*b)] for u in a]


def nonzeros(a):
    return [(i, j, x) for i, row in enumerate(a) for j, x in enumerate(row) if x]


def rank(a):
    a = [[Q(x) for x in row] for row in a]
    r = 0
    for j in range(len(a[0])):
        p = next((i for i in range(r, len(a)) if a[i][j]), None)
        if p is None:
            continue
        a[r], a[p] = a[p], a[r]
        for i in range(r+1, len(a)):
            if a[i][j]:
                ratio = a[i][j]/a[r][j]
                a[i] = [x-ratio*y for x,y in zip(a[i], a[r])]
        r += 1
    return r


def families(n, c):
    """Yield Z, P, and (lambda, projection) pairs before transposition."""
    indices = range(n)
    eye = matrix(n, [(i, i, 1) for i in indices])

    def unit(i, j):
        return matrix(n, [(i, j, 1)])

    def split(p):
        return [(1, p), (0, add(eye, p, -1))]

    for i in range(n-1):
        z = matrix(n, [(h,j,s*(c if (i,j)==(0,1) else 1))
                       for h,s in ((i,1),(n-1,-1)) for j in indices])
        p = unit(i, i)
        yield z, p, split(p)

    for i, j in product(indices, repeat=2):
        if i == j:
            continue
        z = matrix(n, [(i, j, -1)])
        d = add(unit(i, i), unit(i, j), -1)
        if c!=1 and (i,j)==(0,1):
            p = add(d, unit(0,0), c-1)
            if c:
                proj = add(unit(0,0), unit(0,1), -Q(1,c))
                yield z, p, [(c,proj), (0,add(eye,proj,-1))]
            else:
                # One extra rank. I-E12 has full rank, E12 has rank one.
                yield z, p, [(-1,unit(0,1)), (0,add(eye,unit(0,1),-1))]
        elif c!=1 and (i,j)==(2,1):
            p = add(d, unit(0,0), 1-c)
            yield z, p, [(1,d), (1-c,unit(0,0)), (0,add(add(eye,d,-1),unit(0,0),-1))]
        else:
            yield z, d, split(d)


def verify(n, m, c=1):
    """Accumulate the coefficient of every A_ij B_kl in every output."""
    assert m>=1 and n>=2 and (c==1 or (m,n)==(3,3))
    indices = range(n)
    eye = matrix(n, [(i,i,1) for i in indices])
    base = matrix(n, [(n-1,j,1) for j in indices])
    families_used = list(families(n,c))
    assert len(families_used)==n*n-1
    for z,p,projs in families_used:
        assert rank(z)==1 and sum(z[i][i] for i in indices)==0
        assert not sum(base[i][j]*v for i,j,v in nonzeros(p))
        for other,_,_ in families_used:
            assert sum(other[i][j]*v for i,j,v in nonzeros(p)) == (other is z)
        total = moment = matrix(n, [])
        for lam,proj in projs:
            total = add(total, proj)
            moment = add(moment, proj, lam)
            if c or p!=matrix(n,[(0,1,-1)]):
                assert mul(proj,proj)==proj
        assert total==eye and moment==p

    check = defaultdict(int)
    cost = 0
    for offset in range(0,m,n):
        width = min(m-offset,n)
        # b times the trace of the truncated row block, placed on its diagonal.
        cost += 1
        for i,j,k in product(range(width),range(width),indices):
            check[offset+i,i,offset+j,j,k,k] += 1
        for z,p,projs in families_used:
            by_lambda = {}
            for lam,proj in projs:
                by_lambda[lam] = add(by_lambda.get(lam,matrix(n,[])),proj)
            for lam,proj in by_lambda.items():
                chunk = [row[:width] for row in proj[:width]]
                cost += rank(chunk)
                for (j,i,a),(h,l,b),(r,s,d) in product(
                        nonzeros(chunk),nonzeros(z),nonzeros(add(p,eye,-lam))):
                    check[offset+i,l,offset+j,h,r,s] += a*b*d
    for i,j,h in product(range(m),indices,indices):
        check[i,j,i,h,h,j] -= 1
    assert not any(check.values())
    assert cost==m*(n*n-1)+ceil(m/n)+(c==0)
    return cost


def energy_check():
    """Independently check the minors and the strict p=1/10 comparison."""
    eye = [[1,0],[0,1]]
    forms = [[1,0,0,1]]
    squares = [4]   # A maps to trace(A) I
    for z,p,projs in families(2,1):
        for lam,proj in projs:
            assert rank(z)==rank(proj)==1
            forms.append(sum(add(p,eye,-lam),[]))
            squares.append(prod(sum(x*x for _,_,x in nonzeros(a)) for a in (z,proj)))
    assert sorted(squares)==[2]*4+[4]*3

    def determinant(rows):
        total = 0
        for perm in permutations(range(4)):
            inversions = sum(perm[i]>perm[j] for i,j in combinations(range(4),2))
            total += (-1)**inversions*prod(rows[i][j] for i,j in enumerate(perm))
        return abs(total)

    minors = [determinant(rows) for rows in combinations(forms,4)]
    assert sorted(minors)==[0]*15+[1]*20
    a,b,c = Q(107178,100000),Q(103527,100000),Q(9278,10000)
    assert a**10>2 and b**20>2 and 20*c**40<1 and 3*a+4*b<8*c
    return dict(trees=20, squared_singular_values=squares,
                trial_upper=str(3*a+4*b), invariant_lower=str(8*c))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    ordinary = {n:[verify(n,m) for m in range(1,2*n+2)] for n in range(2,7)}
    singular = {str(c):verify(3,3,c) for c in (1,Q(1,2),Q(1,1000),Q(-1,1000),0)}
    print(json.dumps(dict(rows_starting_at_one=ordinary, deformed_3_by_3=singular,
                          energy=energy_check()),indent=2))
