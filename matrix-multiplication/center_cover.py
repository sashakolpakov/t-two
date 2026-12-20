"""Use one re-centered outer base, with the same recursion and rim as grid_reuse.

The fixed reference is exactly grid_reuse.build(..., False). No grid
uses a cheaper center in this supplemental comparison.
"""
from array import array

from batch_only import BASES
from center_origin import saving
from eisenstein import exterior
from grid_reuse import build
from path_prices import steps, tables
from weighted_cover import Prices, rim_minimum


def offers(limit):
    menu = [(d,r,a-saving(b)*4**j)
            for (d,r,a,*_),(_,_,_,b,j) in zip(steps(), BASES, strict=True)
            if b >= 10]
    real = None
    out = []
    for mode in range(3):
        t = tables(limit, real, mode == 2)
        if mode == 0:
            real = t
        f, w = t[0].value, t[0].width
        z = f[:]
        for n in range(1,limit+1):
            for d,r,a in menu:
                v = (n-1)//d+1
                z[n] = min(z[n], r*f[v]+w*a*v*v)
        out.append(Prices(w,z,None))
    return out[0], exterior(out[1],out[2])


def check(reference, revised, limit):
    for f,g,h in zip(reference, revised, offers(limit), strict=True):
        z = Prices(h.width,array("Q",(min(x,y) for x,y in zip(g.value,h.value))),None)
        rows = [(n,rim_minimum(f,n),rim_minimum(z,n)) for n in range(1,limit+1)]
        if any(x[0] < y[0] for n,x,y in rows):
            raise ArithmeticError("reference cheaper")
        ties = [n for n,x,y in rows if x[0] == y[0]]
        print("width", h.width, "last ties", ties[-20:])
        print("selected comparisons", [(n,x,y) for n,x,y in rows
              if n in (128,147,148,256,258,259,494,495,ties[-1]+1)])
        bound = min(
            (10**9*(x[0]-y[0])//x[0],n) for n,x,y in rows if n > ties[-1])
        expected = {1:(227,(88897,463)), 2:(147,(1402865,495))}
        if limit != 496 or (ties[-1],bound) != expected[h.width] or 128 not in ties:
            raise ArithmeticError(("changed center coverage",ties[-1],bound))
        print("minimum gain in ppb after last tie", bound)


if __name__ == "__main__":
    check(build(496,False),build(496,True),496)
