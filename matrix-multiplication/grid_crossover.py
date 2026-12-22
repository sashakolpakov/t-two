"""Certificate for the nine-label grid against a discounted six-label recurrence."""
from collections import Counter
import csv
from functools import cache
from math import prod
import sys
import beyond_six as b


@cache
def point(i,j,k):
    """Classical stop or a standard split, padding odd dimensions."""
    best = (2*j-1)*i*k
    if min(i,j,k)>1:
        a,h,c = ((x+1)//2 for x in (i,j,k))
        best = min(best,7*point(a,h,c)+5*a*h+5*h*c+8*a*c)
    return best


@cache
def poly(name):
    n = len(b.GRIDS[name][0])
    return Counter(n-special.bit_count() for special,_ in b.patterns(name))


def evaluate(poly,t):
    return sum(c*(t-1)**d for d,c in poly.items())


@cache
def charge(name,t):
    if name=="6-cycle":
        r,l,m,z = b.cycle_alias.cost(t)[1:]
        return r,l,m,z
    if name=="6-floor":
        r = b.cycle.cost(t)[0]
        h = evaluate({2:28,3:64,4:46,5:12,6:1},t)
        # Six proper internal nodes each project away at most one label.
        # Grant the known signed-pair saving on all three slots, even at odd t.
        h += 6*((h+t+1)//(t+2))-2*(t-1)**2*((t+1)**2-2)
        return r,h,h,h+r-4*t**4
    assert t%2==0
    r = evaluate(poly(name),t)
    f = [b.joins(name,t,s)+b.stems(name,t,s) for s in range(3)]
    f[2] += r-prod(b.split(name)[:2])*t**sum(b.validate(name)[:2])
    return r,*f


def price(n,name,t):
    key = "6-cycle" if name=="6-floor" else name
    k,i,j = ((n-1)//(f*t**d)+1 for f,d in zip(b.split(key),b.validate(key)))
    r,l,m,z = charge(name,t)
    return l*i*j+m*j*k+z*i*k+r*point(i,j,k)


@cache
def search(e,name):
    """One grid at most. A tree with no grid is always available."""
    n = 1<<e
    best = (point(n,n,n),0,0)
    if e:
        v,h,t = search(e-1,name)
        best = min(best,(7*v+18*(n//2)**2,h,t))
    size = int(name[0])
    step = 1 if size==6 else 2
    # All ordinary points survive, each with at least one multiplication.
    for t in range(2,4096 if size==6 else n+2,step):
        if (t-1)**size>=best[0]:
            break
        best = min(best,(price(n,name,t),n,t))
    return best


def normalized_numerator(v,e):
    return v+6*4**e


def verify():
    for s in range(3):
        root = Counter(6-mask.bit_count() for mask,r in b.patterns("6-cycle") if r[s]==255)
        assert root=={2:28,3:64,4:46,5:12,6:1}
    assert 2**14<7**5 and 7**16<2**45
    # The derivative of (2x+5)/x^(13/16) changes sign at 65/6.
    for m in (10,11):
        assert (5*(2*m+5))**16>=19**16*m**13
    # R >= (734/1000) (2t^2)^p, using p < 45/16.
    for t in range(2,4096):
        r = b.cycle.cost(t)[0]
        assert (1000*r)**16 >= 734**16*(2*t*t)**45
        assert r==evaluate(poly("6-cycle"),t)
        assert sum(charge("6-cycle",t)[1:])>=sum(charge("6-floor",t)[1:])
    # For t >= 4096 use R >= (t-1)^6 and a monotone lower bound.
    assert 4095**(6*16)*10**16 > 28**16*(2*4096**2)**45
    # n >= 2^35 and t < 4096 imply m >= 1024.
    assert (4096-1)**6>2*(1<<14)**3
    for name,start,value in (("6-floor",14,1841630088640),("6-cycle",14,1876230895936)):
        base = normalized_numerator(value,start)
        assert base*10 < 28*7**start
        assert 734*(19*256-30)*7**start > base*1000*5*256
        for e in range(start):
            assert normalized_numerator(search(e,name)[0],e)*7**start>=base*7**e
        for e in range(start,36):
            actual,h,t = search(e,name)
            assert (h,t)==(1<<start,32)
            assert normalized_numerator(actual,e)==base*7**(e-start)
    for e,t,percent in [(18,18,1),(19,18,5),(24,26,14)]:
        witness = price(1<<e,"9-wide",t)
        bound = search(e,"6-floor")[0]
        assert 100*normalized_numerator(witness,e)<(100-percent)*normalized_numerator(bound,e)
    for name in ("8-wide","9-twelve","9-wide"):
        for t in (2,4,8,18,26):
            r,*f = charge(name,t)
            assert b.maps(name,t)==(r,tuple(f))


def rows():
    for e in range(8,25):
        n = 1<<e
        for name in ("6-cycle","6-floor","8-wide","9-twelve","9-wide"):
            v,h,t = search(e,name)
            yield dict(n=n,grid=name,grid_order=h,digit=t,total=v,
                       standard=point(n,n,n),saving_vs_six_pct=round(100*(1-v/search(e,"6-cycle")[0]),6),
                       saving_vs_floor_pct=round(100*(1-v/search(e,"6-floor")[0]),6))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify()
    records = list(rows())
    writer = csv.DictWriter(sys.stdout,fieldnames=list(records[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
