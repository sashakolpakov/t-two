"""Strict arithmetic comparisons at finite product premiums for the small orders.

Read the unresolved pairs from finite_prices and retain every legal border.
Only the last step uses the price ratio. See small-premiums.md.
"""
from fractions import Fraction
from functools import cache

import finite_prices as finite
import offcenter
from binary_fringe import direct
from practical_orders import revised
from section_total import ceil


def remaining(n, w):
    """All remaining public bills, including every unresolved border."""
    yield from finite.exterior(n, w)
    for s in range(n-n//8, n):
        for c, r in finite.exterior(s, w):
            for b in range(1, n+1):
                x, y, z = ceil(n,b), ceil(s,b), ceil(n-s,b)
                count = z*(x*x+x*y+y*y)
                merges = count-x*x-z*(x+y)
                for a, t in finite.exterior(b, w):
                    yield c+count*a+w*(n*n+merges*b*b), r+count*t


@cache
def choices(n, w):
    """A small collection of exact competitors at each public order."""
    out = set(finite.alternatives(n, w))
    # Classical leaves under one shorter square step, optionally under 3M.
    for d, r, a, *_ in revised()[:179]:
        if d>n:
            continue
        v = ceil(n,d)
        c = a*v*v+r*direct(v)
        t = r*v**3
        out.add((c,t) if w==1 else (3*c+5*n*n,3*t))
    if w==1 and n in (28,36,44):
        t = n//4
        k = t//2
        products = 49*(t**3-k**3)
        maps = 3*41*(t*t-4*k*k)+(3*327-2)*k*k
        correction = k*(3*49-sum(taps()))
        out.add((2*products+maps+correction-n*n,products))
    # Extend a real competitor by one untransformed classical rim.
    if w==1 and n>2:
        out.update((c+direct(n)-direct(n-1), r+n**3-(n-1)**3)
                   for c,r in choices(n-1,1))
    return tuple(sorted(out))


@cache
def taps():
    result = offcenter.coverage(True)
    if result!=(14,14,16):
        raise ArithmeticError("free directions")
    return result


def threshold(n,w):
    """Return the largest crossing, with an example attaining it."""
    points = []
    for c,r in set(remaining(n,w)):
        if any(a<c and t==r for a,t in choices(n,w)):
            continue
        prices = [(1+Fraction(a-c,r-t),c,r,a,t) for a,t in choices(n,w) if t<r]
        if not prices:
            raise ArithmeticError(("no strict comparison",w,n,c,r))
        points.append(min(prices))
    return max(points,default=(Fraction(0),))


# Starting side, bound on q/p (strict), last side attaining that bound.
STEPS = {
    1: ((3,85,1,4),(5,145,14,6),(7,979,98,13),(14,929,196,21),
        (22,1123,441,29),(30,181,112,37),(38,1313,1225,45)),
    2: ((2,11,1,3),(4,21,4,5),(6,3,1,7),(8,31,16,9),(10,33,25,11)),
}


def check():
    finite.check()
    for w, first, last in ((1,3,45),(2,2,11)):
        rows = {n:threshold(n,w) for n in range(first,last+1)}
        for start,a,b,end in STEPS[w]:
            ratio,n = max((rows[i][0],i) for i in range(start,last+1))
            if (ratio,n)!=(Fraction(a,b),end):
                raise ArithmeticError((w,start,ratio,n))
            print("width",w,"from",start,"price above",ratio,
                  "last crossing",n,rows[n][1:])
    for n,c,r in ((44,143385,65219),(45,155178,71160)):
        if threshold(n,1)!=(Fraction(1313,1225),c,r,c+440,r-6125):
            raise ArithmeticError(("uneven split",n))


if __name__=="__main__":
    check()
