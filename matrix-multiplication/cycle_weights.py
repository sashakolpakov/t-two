"""Put odd-cycle weights on block copies, preserving unshifted projections.

Prices include address aliases, the union of both orientations' live reads,
both input maps, the test transpose and all zero padding at regular cuts.
"""
from functools import cache
from itertools import product

import cycle_alias
import cycle_eight
import cycle_projection
import cycle_prune
import partial_lanes
from cycle_eight import AXES, CODES, SLOTS


def scaled(point, s):
    """The predicate does not use either label in group s."""
    return (0 in point[2:] if s == 0 else
            0 in point[:2] if s == 1 else False)


def pair_count(t, a, b, exceptions):
    """Pairs per star with one or two exceptional symbols allowed."""
    u = t-1-a-b
    if not u:
        return a**4+b**4

    def choices(n):
        return (n+exceptions)**2-exceptions

    return u*u*choices(t-1)+sum((h*h-u*u)*choices(h) for h in (u+a,u+b))


def aliases(t, a, b):
    """Slot 1 uses unscaled pairs only, excluding zero among k,l."""
    return tuple(2*pair_count(t,a,b,2-int(t%2 and s == 1)) for s in SLOTS)


@cache
def support(t,a,b):
    """Use the unshifted pattern counts also at odd lengths.

    With no unmarked ordinary digit retain the earlier conservative cut
    formulas by evaluating their polynomials directly at either parity.
    """
    z = t-1
    if a+b < z:
        return tuple(sum(n*a**x*b**y*(z-a-b)**u for (x,y,u),n in c.items())
                     for c in cycle_projection.counts(False))
    previous = sum(n*z**i for i,n in enumerate(cycle_eight.ADDS))
    h = previous-6*(2*a*b*z**3-(a*b)**2*z)
    return (cycle_eight.cost(t)[0]-3*(a*b)**2*((t+2)**2-3), h, h, h)


@cache
def cost(t, a=0, b=0):
    """Capacity, point count, left, right, test after transposition."""
    if t < 2 or min(a,b) < 0 or a+b >= t or bool(a) != bool(b):
        raise ValueError("invalid digit cut")
    q = 2*(t*t-a*b)
    r,*joins = support(t,a,b)
    fibres = 4*((t+1)**4-t**4)
    copies = 4*(t+1)**4*(t%2)
    saved = cycle_prune.addition_discount(t)
    pairs = aliases(t,a,b)
    maps = [(t-1)*fibres+joins[s]-saved[s]-pairs[s] for s in SLOTS]
    # Slot zero has no nonunit ratio. Each other fibre can need one scale.
    maps[0] += copies
    maps[1] += copies+(t%2)*fibres
    maps[2] += (t%2)*fibres+r-q*q
    if min(r,*maps) <= 0:
        raise ArithmeticError("negative cost")
    return q,r,*maps


def check_support():
    """All exclusion patterns, including both weight flags together."""
    cycle_alias.check_structure()
    for p in product(range(4), repeat=6):
        if not all(any(all(p[j] != s for j in AXES[c][s]) for c in CODES)
                   for s in SLOTS):
            continue
        if sum(scaled(p,s) for s in SLOTS) != p.count(0):
            raise ArithmeticError(("wrong exponent",p))
        for s in SLOTS:
            for j in (2*s,2*s+1):
                if scaled(p,s) != scaled(p[:j]+(3,)+p[j+1:],s):
                    raise ArithmeticError("weight depends on omitted coordinate")
    for s,bit in product(SLOTS,range(2)):
        for k,l in product(range(4),repeat=2):
            if s in (k,l) or (k == l < 3) or (s == 1 and 0 in (k,l)):
                continue
            p,q = cycle_alias.addresses(s,bit,3,3,3,k,l)
            if scaled(p,s) or scaled(q,s):
                raise ArithmeticError("scaled pair in unscaled table")
    for t in range(4,65):
        for a in range(1,min(5,(t-1)//2)+1):
            b = t-1-a
            if t%2 == 0:
                q,r,*raw = partial_lanes.cut(t,a,b)
                v,u,*revised = cost(t,a,b)
                if (v,u)!=(q,r) or any(x-y != i+j for x,y,i,j in
                        zip(raw,revised,cycle_prune.discount(t),aliases(t,a,b),strict=True)):
                    raise ArithmeticError("saturated cut price")
        if pair_count(t,0,0,2) != (t-1)**2*((t+1)**2-2):
            raise ArithmeticError("uncut pair count")


def catalog(p):
    """Keep all old offers and apply the same binary transport to new ones."""
    import reuse_catalog
    yield from reuse_catalog.catalog(p)
    if p != 1:
        return
    for t in range(4,65):
        for a in range(1+min(5,(t-1)//2)):
            for b in range(a,1+min(10,t-1-a)) if a else (0,):
                if t%2 and a+b == t-1:
                    continue
                q,r,l,m,z = cost(t,a,b)
                for j in range(5):
                    size = 4**j
                    change = j*size*q*q//4
                    extra = 2*r*(7**j-size)
                    yield (q*2**j,r*7**j,(l+m)*size+extra+2*change,
                           z*size+extra+change,("routed",t,(a,b),j))


def rectangular_catalog(p):
    import reuse_catalog
    if p == 1:
        for q,*data in catalog(p):
            yield q,q,*data
    else:
        yield from reuse_catalog.rectangular_catalog(p)


def shared_catalog(p):
    import reuse_catalog
    return reuse_catalog.shared_catalog(p)


if __name__ == "__main__":
    import sys
    check_support()
    for args in ((2,), (3,), (4,1,1), (5,1,1)):
        cycle_alias.check(*args,routed=sys.modules[__name__])
