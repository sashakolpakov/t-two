"""Checks for continuum.md and resolution-limit.md. Run with python3 -B -S.

Uses only integers and fractions for identities, incidence, the local minor
and the two transition brackets. The last table gives rounded values of
analytic upper bounds, not measured minima or a numerical search.
"""
from fractions import Fraction as Q
from itertools import combinations, permutations, product
import json
from math import exp, log, log1p, prod, sqrt


def unit(n, i):
    return tuple(int(i == j) for j in range(n))


def determinant(rows):
    """Fraction-free elimination (integral input)."""
    a = [list(row) for row in rows]
    n = len(a)
    assert all(len(row) == n for row in a)
    sign = previous = 1
    for j in range(n-1):
        k = next((i for i in range(j,n) if a[i][j]), None)
        if k is None:
            return 0
        if k != j:
            a[j],a[k] = a[k],a[j]
            sign = -sign
        pivot = a[j][j]
        for i in range(j+1,n):
            for k in range(j+1,n):
                num = a[i][k]*pivot-a[i][j]*a[j][k]
                a[i][k], rem = divmod(num,previous)
                assert not rem
        previous = pivot
    return sign*a[-1][-1]


def simple(factors):
    return tuple(prod(terms) for terms in product(*factors))


def total(terms):
    return tuple(map(sum,zip(*terms,strict=True)))


def scaled(x,c):
    return tuple(t*c for t in x)


def plus(x,y):
    return tuple(u+v for u,v in zip(x,y,strict=True))


def proj(axes,i,j):
    a,b = axes[j]
    num = simple((axes[i],(-b,a)))
    den = num[0]+num[3]
    assert abs(den)==1
    return tuple(v//den for v in num)


# The usual Euclidean coefficient convention for tr(ABC).
MONOMIALS = [(2*i+h,2*h+j,2*j+i) for i,h,j in product(range(2),repeat=3)]
TARGET = tuple(int(row in MONOMIALS) for row in product(range(4),repeat=3))


def transpose(u):
    return (u[0],u[2],u[1],u[3])


def seven():
    axes = ((1,0),(0,1),(1,1))
    eye = (1,0,0,1)
    terms = [(eye,)*3]
    for i,j,k in permutations(range(3)):
        terms.append(tuple(proj(axes,x,y) for x,y in ((i,j),(j,k),(k,i))))
    signed = [scaled(simple(map(transpose,t)), -1 if i else 1)
              for i,t in enumerate(terms)]
    assert total(signed) == TARGET
    mode = [term[0] for term in terms]
    triples = []
    for indices in combinations(range(7),3):
        if all(determinant([[mode[i][j] for j in cols] for i in indices])==0
               for cols in combinations(range(4),3)):
            triples.append(indices)
            assert indices[0]==0 and plus(mode[indices[1]],mode[indices[2]])==eye
    assert len(triples)==3
    tangent = []
    for term in terms:
        for slot,x in enumerate(term):
            first = next(i for i,t in enumerate(x) if t)
            for i in range(4):
                if slot and i==first:
                    continue
                factors = list(term)
                factors[slot] = unit(4,i)
                tangent.append(simple(factors))
    assert len(tangent)==70
    minor = [[col[i] for j,col in enumerate(tangent) if j not in (43,54,55,60,63,65,66,67,69)]
             for i in range(64) if i not in (21,42,63)]
    det = determinant(minor)
    assert abs(det)==1
    return dict(coefficients=len(TARGET), dependent_triples=triples, minor_order=len(minor),
                determinant=det)


def balanced():
    # Coordinates in the basis columns (1,0), (-1/2,sqrt(3)/2).
    # The third line is their sum. The metric is [[2,-1],[-1,2]]/2.
    g = ((2,-1),(-1,2))
    inv = ((2,1),(1,2))
    axes = ((1,0),(0,1),(1,1))
    def inner(a,b):
        return Q(sum(a[2*i+j]*b[2*k+l]*g[i][k]*inv[j][l]
                     for i,j,k,l in product(range(2),repeat=4)),3)
    eye = (1,0,0,1)
    rays = [proj(axes,i,j) for i,j in permutations(range(3),2)]
    assert inner(eye,eye)==2
    assert all(inner(x,x)==Q(4,3) for x in rays)
    assert all(inner(x,eye)==1 for x in rays)
    norm_sq = [inner(eye,eye)**3]+[inner(x,x)**3 for x in rays]
    assert sum(norm_sq)==Q(200,9)
    return dict(squared_term_norms=list(map(str,norm_sq)), sum_sq=str(sum(norm_sq)))


def witness(order,h):
    # Coordinates for A_00, B_10, C_11. They lie in six distinct monomials.
    poles = (0,2,3)
    pieces = []
    intact = []
    for mon in MONOMIALS:
        varying = [j for j in range(3) if order==3 or mon[j]!=poles[j]]
        if len(varying)!=order:
            intact.append(mon)
            pieces.append(simple(unit(4,i) for i in mon))
            continue
        for signs in product((-1,1),repeat=order):
            factors = [unit(4,i) for i in poles]
            for j,sign in zip(varying,signs,strict=True):
                factors[j] = plus(factors[j], scaled(unit(4,mon[j]),sign*h))
            pieces.append(scaled(simple(factors),prod(signs)/(2*h)**order))
    assert total(pieces)==TARGET
    assert intact==([] if order==3 else [(1,3,2),(2,0,1)])
    return dict(order=order,h=str(h),raw_terms=len(pieces),intact=intact)


def intervals():
    def cubic(x):
        return x**3-x**2-1
    def second(x):
        return 2*x*x-5
    result = []
    for fn,n in ((cubic,1465571231876),(second,1581138830084)):
        a,b = Q(n,10**12),Q(n+1,10**12)
        assert fn(a)<0<fn(b)
        result.append([str(a),str(b)])
    return result


def bounds(p,r):
    """h=p epsilon /128. Epsilon=r^(-1/p), except at r=1 use p^2.

    Each normalized perturbed vector lies within 2h of its pole. The
    inflated covering ball therefore costs a factor (1+order*p/64)^64.
    Replace h by p/128 in (1+h)^order to round the mass bound upwards.
    """
    logeps = -log(r)/p if r>1 else 2*log(p)
    logh = logeps+log(p/128)
    def bound(order,ordinary):
        logmass = log((8-ordinary)/2)+order*(log1p(p/128)-logh)
        return ordinary+2*exp(p*logmass+64*log1p(order*p/64))
    seven_cost = sqrt(8)**p+6*(8/sqrt(27))**p
    choices = [bound(3,0),bound(2,2),seven_cost]
    limit = min(2*r**3,2*r**2+2,7)
    assert min(choices)>=limit-1e-12
    return [p,r,*[round(x,8) for x in choices],round(limit,8)]


def report():
    return dict(seven=seven(),balanced=balanced(),crossing_brackets=intervals(),
                signed_differences=[witness(k,Q(1,d)) for d in (8,257,10**6) for k in (2,3)],
                bound_columns=['p','r','cubic','quadratic','balanced','limit'],
                upper_bounds=[bounds(p,r) for r in (1,1.2,1.5,1.7)
                              for p in (0.001,0.0001,0.00001)])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("checks require assertions")
    print(json.dumps(report(),indent=2))
