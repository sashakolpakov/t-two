"""A single strict improvement in both charges for every equal-cost minimizer.

Keep both coordinates of the reference visible. At a cost tie take the
worst guaranteed map saving and the fewest disjoint two-by-two cubes
separately. See joint-bound.md for induction beyond the finite check.
"""
from array import array
from fractions import Fraction

import origin_prices
import path_sums
import pinned_boundary
from batch_only import BASES
from pinned_prices import sheared


LAST = 224
LIMIT = LAST*32
OLD = origin_prices.PRIOR


def discounts():
    """Map savings before multiplying by width and child area."""
    menu = sheared()[:len(OLD)]
    for a,b,(_,_,_,side,j) in zip(OLD,menu,BASES,strict=True):
        if a[:2]!=b[:2] or a[3:]!=b[3:]:
            raise ArithmeticError("product count or paths changed")
        extra = 0
        if side>=10:
            extra = 4**j*(pinned_boundary.saving(side)+path_sums.saving(side))
        yield a[2]-b[2],extra


def steps():
    if len(OLD)!=179:
        raise ArithmeticError("control")
    for (d,r,a,e,q,z),(x,y) in zip(OLD,discounts(),strict=True):
        u = e*q
        gain = x+y
        if not (2<=d<=1024 and r-4*u>=d*d and gain>=0):
            raise ArithmeticError(("isolated children",d,r,u))
        if d>32 and 16*gain<35*d*d:
            raise ArithmeticError(("large step",d,gain))
        yield d,r,a,u,z,gain


def prefix(mode,tables,real,menu):
    base = tables[mode][0]
    w = base.width
    price = base.value
    shared = tables[mode][1].value
    gain = array("Q",[0])
    cubes = array("Q",[0])
    ties = 0
    low = (Fraction(1000),0)
    for n in range(1,LIMIT+1):
        target = price[n]
        offers = []
        if mode!="encoded":
            offers.append((w*(2*w*n-1)*n*n,0,w*w*(n//2)**3))
        if w==2:
            amount = 4 if mode=="encoded" else 5
            offers.append((3*tables["real"][0].value[n]+amount*n*n,
                           3*real[0][n],3*real[1][n]))
        if n>1:
            x,y,h = (n+2)//3,(n+1)//2,(n+5)//6
            offers.append((15*price[x]+60*price[h]+w*(22*x*y+36*x*x),
                           15*gain[x]+60*gain[h]+w*x*(2*y-x),
                           15*cubes[x]+60*cubes[h]))
            for d,r,a,u,z,g in menu:
                v = (n-1)//d+1
                area = w*v*v
                unshared = r*price[v]+a*area
                if unshared<=target:
                    offers.append((unshared,r*gain[v]+g*area,r*cubes[v]))
                if u:
                    # Do not count any map saving or leaf inside a shared path.
                    split = unshared+u*(shared[v]-4*price[v])-z*area
                    if split<=target:
                        count = r-4*u
                        offers.append((split,count*gain[v]+g*area,count*cubes[v]))
        if min(c for c,_,_ in offers)!=target:
            raise ArithmeticError(("minimum",mode,n))
        best = [(g,b) for c,g,b in offers if c==target]
        ties += int(len(best)>1)
        gain.append(min(g for g,b in best))
        cubes.append(min(b for g,b in best))
        if n>1 and 9*cubes[n]<w*n*n:
            raise ArithmeticError(("too few cubes",mode,n,cubes[n]))
        if n>LAST:
            low = min(low,(Fraction(gain[n],w*n*n),n))
            if 16*gain[n]<35*w*n*n:
                raise ArithmeticError(("insufficient gain",mode,n,gain[n]))
    print(mode,"orders with tied branches",ties,"lowest normalized map saving",*low)
    return gain,cubes


def short_cores(tables):
    """A border with core below 225 cannot tie the full square in this range."""
    for w in (1,2):
        prices = [0]
        for n in range(1,257):
            if w==1:
                prices.append(tables["real"][0].value[n])
            else:
                prices.append(min(tables["cartesian"][0].value[n],
                                  tables["encoded"][0].value[n]+9*n*n))
        gap = None
        for n in range(231,257):
            for s in range(n-n//8,LAST+1):
                for b in range(1,n+1):
                    x,y,z = ((u-1)//b+1 for u in (n,s,n-s))
                    calls = z*(x*x+x*y+y*y)
                    merges = calls-x*x-z*(x+y)
                    cost = prices[s]+calls*prices[b]+w*(n*n+merges*b*b)
                    if cost<=prices[n]:
                        raise ArithmeticError(("short core",w,n,s,b))
                    item = cost-prices[n],n,s,b
                    gap = min(gap,item) if gap is not None else item
        print("width",w,"smallest short-core excess and placement",*gap)


def check():
    menu = tuple(steps())
    tables = origin_prices.build(OLD,LIMIT)
    real = prefix("real",tables,None,menu)
    for mode in ("cartesian","encoded"):
        prefix(mode,tables,real,menu)
    short_cores(tables)
    print("Checked all three modes through",LIMIT)


if __name__=="__main__":
    check()
