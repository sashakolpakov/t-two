"""Leading RMS factor when the exceptional weight m is of order sqrt(t).

Take w=(-m,-m,m,1,...,1,-1,...,-1) with zero sum and m^2/t -> lambda>0.
For the exact point-product energy S in heavy.py, compute the integer
Laurent polynomial F such that S/t^6 -> F(lambda). In a fixed pattern
with h exceptional labels, distinct ordinary choices have multiplicity
(t-1)...(t-6+h), and repeated choices have one power less. The squared
point weight is m^(2h). All local Gram entries are uniformly bounded for
fixed lambda. After division by t^6 only distinct choices survive, each
pattern carrying weight lambda^h.

The four axes of a block read P or D independently. In a P row the
exceptional copy is e_0. At the pivot the exceptional coefficient is
-w_h/w_p and all ordinary coefficients have magnitude 1/m. A D row
is e_0/w_h at the exceptional point and a constant row of magnitude
1/m at its pivot. Ordinary rows are signed coordinate vectors. Their
overlap with any pivot is O(1/m), regardless of the ordinary signs.
Thus the surviving local Grams are affine in 1/lambda. We sum the
six-label expressions using integer arithmetic, keeping both leaves
of each repeated block and their signs. This is an independent limit
calculation and does not fit a polynomial to finite samples.

Run python3 -B -S networks/asymptotic.py > networks/asymptotic.json
in matrix-multiplication.
"""
from collections import Counter
from fractions import Fraction as Q
from math import sqrt
import json

from heavy import AXES, ORDER, SLOTS, alias_sign, dual, gpu_sign, patterns


def gram(s,h,pt,j,k):
    """Limiting inner product as a pair (constant, coefficient of 1/lambda)."""
    p = 3-s-h
    u,v = pt[j],pt[k]
    assert s not in (u,v)
    if 3 in (u,v):
        return (int(j==k),0)
    if u==v==p:
        return (int(not dual(s,h)),1)
    if dual(s,h):
        return (0,0)
    if u==v==h:
        return (1,0)
    assert {u,v}=={h,p}
    signs = (-1,-1,1)
    return (-signs[h]*signs[p],0)


def multiply(a,b):
    values = [0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        if x:
            for j,y in enumerate(b):
                values[i+j] += x*y
    return values


def slot(s,pt,active,sign):
    """Squared Frobenius norm of one aggregate row, in powers of 1/lambda."""
    poly = [0]*5
    for c in active:
        for d in (c,c^(1<<s)):
            if d<c or d not in active:
                continue
            f = [1 if c==d else 2*sign(c,s)*sign(d,s)]
            for a,(j,k) in enumerate(zip(AXES[c][s],AXES[d][s])):
                f = multiply(f,gram(s,ORDER[s][a//2],pt,j,k))
            for i,n in enumerate(f):
                poly[i] += n
    return poly


def leading(sign):
    total = Counter()
    for pt,active in patterns():
        h = 6-pt.count(3)
        poly = [1]
        for s in SLOTS:
            poly = multiply(poly,slot(s,pt,active[s],sign))
        for i,n in enumerate(poly):
            total[h-i] += n
    return {d:n for d,n in sorted(total.items()) if n}


def optimum(F):
    """F(exp(x)) is strictly convex and diverges at both ends."""
    assert min(F)<0<max(F) and all(coef>0 for coef in F.values())

    def derivative(u):
        return sum(d*n*u**(d-min(F)) for d,n in F.items())

    def value(u):
        return sum(n*u**d for d,n in F.items())

    lo,hi = Q(1,2),Q(1)
    assert derivative(lo)<0<derivative(hi)
    for _ in range(64):
        mid = (lo+hi)/2
        if derivative(mid)<0:
            lo = mid
        else:
            hi = mid
    # Round the bracket outwards to decimal rationals and verify both endpoints.
    den = 10**15
    lo,hi = Q(int(den*lo),den),Q(int(den*hi)+1,den)
    assert derivative(lo)<0<derivative(hi)
    lower = sum(n*(lo if d>=0 else hi)**d for d,n in F.items())
    upper = min(value(lo),value(hi))
    assert 0<upper-lower<Q(1,10**10)
    return dict(lambda_rational_bracket=[str(lo),str(hi)],lambda_approx=float((lo+hi)/2),
                m_over_sqrt_t=sqrt((lo+hi)/2),energy_approx=float((lower+upper)/2),
                rms_factor=sqrt((lower+upper)/16),
                rms_factor_at_lambda_one=sqrt(value(Q(1))/8))


def report():
    terms = {f.__module__:leading(f) for f in (gpu_sign,alias_sign)}
    expected = {-2:216,-1:1656,0:5116,1:4440,2:956}
    assert all(f==expected for f in terms.values())
    return dict(limit="S/t^6 as a Laurent polynomial in lambda = lim m^2/t",
                coefficients=terms,minimum=optimum(expected))


if __name__ == '__main__':
    print(json.dumps(report(),indent=2))
