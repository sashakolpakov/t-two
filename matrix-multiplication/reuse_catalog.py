"""Keep the grid menu and reprice its linear maps. See grid-reuse.md."""
from functools import cache

import cycle_alias
import cycle_prices as base
import grid_alias
import weighted_pivots


@cache
def reductions(method, t, a):
    """Three map savings at point width one, before binary transport."""
    if method == "cut":
        x,y = a
        if x+y == t-1:
            # Restrict the four variable symbols and the free anchor
            # to X alone, or to Y alone. No ordered pair disappears.
            return (2*(x**4+y**4),)*3
        gain = cycle_alias.discount(t,x,y)
    elif method in ("cycle", "shift"):
        gain = cycle_alias.discount(t)
    elif method in (23,24):
        return weighted_pivots.discount(method,t)
    else:
        return grid_alias.discount(method,t,a)
    # On odd cycles the lower active slot zero never sees weight -(t+1)
    # among its digits or at its sum. Leave translation costs intact.
    return gain[0]+4*(t%2)*((t+1)**4-t**4), gain[1], gain[2]


def reprice(p, r, ab, out, tag):
    method, t, a, j = tag
    l,m,z = reductions(method,t,a)
    if p in (23,24):
        # These square-only catalog entries store all three maps together.
        ab -= 4**j*(l+m+z)
    else:
        ab -= 4**j*(l+m)
        out -= 4**j*z
    if min(l,m,z,ab,out) < 0 or l+m+z == 0 or r <= 0:
        raise ArithmeticError(("missing grid improvement", tag))
    return r, ab, out, tag


def catalog(p):
    for q, *data in base.catalog(p):
        yield q, *reprice(p, *data)


def rectangular_catalog(p):
    for q, inner, *data in base.rectangular_catalog(p):
        yield q, inner, *reprice(p, *data)


def shared_catalog(p):
    """First two left arrays use improved encoders. The third reuses copies."""
    for q, r, linear, tag in base.shared_catalog(p):
        method, t, a, j = tag
        l,m,z = reductions(method,t,a)
        direct = grid_alias.shared_copies(p, q//2**j)
        drop = (2*l+3*m+3*z+direct)*4**j
        if not 0 < drop < linear:
            raise ArithmeticError(("shared charge", tag))
        yield q, r, linear-drop, tag
