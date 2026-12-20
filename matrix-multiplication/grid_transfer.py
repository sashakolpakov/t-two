"""Every menu entry reduces the price of a grid through all recursive levels.

Only the finite catalog is needed. Rectangular point prices have their
own unbounded proof in rectangle_transfer.py. See grid-reuse.md.
"""
from collections import Counter

import cycle_prices as ref
import path_prices
import rectangle_transfer as rt
import reuse_catalog as new
from path_bounds import M
from section_total import ceil


def check():
    """Compute one integer K converting any grid's advantage into saved work."""
    totals = Counter()
    worst = {}
    def offer(kind, p, q, r, gain, label, rect=False):
        if not (min(p,q,r,gain) > 0 and isinstance(gain, int)):
            raise ArithmeticError(("no gain", kind, label))
        # At most h successive plain binary recursions cover width q.
        h = (q-1).bit_length()
        factor = p*7**h
        if rect:
            # One rectangular fallback is <= 6F(x) per row.
            factor *= 6
            small = ceil(factor*(4*(rt.START-1)+5), gain)
            large = ceil(6*factor*max(rt.DEN,rt.PARTIAL_DEN), r)
        else:
            small = ceil(factor*(4*(M-1)+5), gain)
            large = ceil(6*factor*1000, 9*r)
        totals[kind] += 1
        k = max(small,large)
        if k > worst.get(kind,(0,))[0]:
            worst[kind] = k,label
    if not ((2,7,15) in [x[:3] for x in path_prices.steps()] and rt.START >= 3):
        raise ArithmeticError("binary fallback")
    for p in ref.METHODS:
        for old, changed in zip(ref.catalog(p), new.catalog(p), strict=True):
            q,r,l,z,tag = old
            if (q,r,tag) != (changed[0],changed[1],changed[-1]):
                raise ArithmeticError("changed square axes")
            offer("square", p,q,r,l+z-changed[2]-changed[3],tag)
        if p not in (1,12,14):
            continue
        for old, changed in zip(ref.rectangular_catalog(p),
                                new.rectangular_catalog(p), strict=True):
            q,h,r,l,z,tag = old
            if (old[:3] != changed[:3] or tag != changed[-1] or
                    not 3*q <= 4*h <= 4*q or l < changed[3] or z < changed[4]):
                raise ArithmeticError(("rectangle shape or map", tag))
            offer("rectangle", p,q,r,l+z-changed[3]-changed[4],tag,True)
            if p == 14 and tag[2] == 0:
                if q != h:
                    raise ArithmeticError("partial lane cone")
                offer("partial", p,q,r,l+z-changed[3]-changed[4],tag,True)
        if p != 1:
            for old, changed in zip(ref.shared_catalog(p),new.shared_catalog(p),strict=True):
                q,r,a,tag = old
                if (old[:2],tag) != (changed[:2],changed[-1]):
                    raise ArithmeticError("changed triple")
                offer("triple",3*p,q,r,a-changed[2],tag)
    for kind in totals:
        print(kind, totals[kind], "worst coefficient and tag", *worst[kind])
    k = max(v[0] for v in worst.values())
    print("K", k, "uniform saving at least 1 /", 1000+999*k)
    expected = {"square":14435, "rectangle":13928, "triple":2525, "partial":195}
    if totals != expected or k != 12347985772213:
        raise ArithmeticError(("unexpected transfer certificate", totals, k))
    return k


if __name__ == "__main__":
    rt.check_tensor()
    rt.induction()
    rt.check_band()
    check()
