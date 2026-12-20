"""Charge shared child maps on disjoint four-term paths.

Build integer cost tables, including the extra price of a real product
under each successive output merge. See path-sharing.md for the contract.
"""
from array import array
from functools import cache

import boundary_origin
import hk_maps
import path_shear
from batch_only import BASES
from eisenstein import exterior
from four_maps import REWEIGHTED
from section_total import ceil
from transported import prices
from weighted_cover import Prices


@cache
def steps(*, closing=False, gauge=False):
    """width, products, shortened linear bill, paths, binary rank, rebate."""
    if gauge and not closing:
        raise ValueError("corner gauge uses the shortened closing circuit")
    result = []
    for d, r, a, b, j in BASES:
        e, q, h = 0, 7**j, 4**j
        if b >= 10:
            a -= h*(path_shear.saving(b)+boundary_origin.saving(b))
            if closing:
                import center_origin
                import preweighted_boundary
                a -= h*(center_origin.saving(b)+preweighted_boundary.saving(b))
                if gauge:
                    import corner_gauge
                    a -= h*corner_gauge.saving(b)
            e = path_shear.paths(b)
        if closing and b == 4:
            from four_left import MAPS
            a -= h*(REWEIGHTED-MAPS)
        rebate = e*(4*(q-h)+h)
        if not (d == b*2**j and r % q == 0 and 4*e*q <= r and
                0 <= rebate <= a <= 53*(r-d*d)):
            raise ArithmeticError("step constants")
        result.append((d, r, a, e, q, rebate))
    return tuple(result)


def path_weights(k, charges=(1,1)):
    """Coefficients of unit-cost C and product count R for a depth-k path."""
    p,q = charges
    if not (isinstance(p,int) and isinstance(q,int) and 0 <= p <= q and q > 0):
        raise ValueError("expected integer operation charges 0 <= p <= q, q positive")
    alpha = p*3**k
    return alpha, (p+q)*4**k-2*alpha


def tables(limit, real=None, encoded=False, shared=True, *, closing=False, gauge=False,
           charges=(1,1), menu=None, hk_maps_cost=None):
    """Use a custom square menu only with a matching path decoder."""
    if limit < 1 or (encoded and real is None):
        raise ValueError("order or coordinate system")
    w = 1 if real is None else 2
    inputs,outputs = ((hk_maps.INPUTS if closing else 34,21)
                      if hk_maps_cost is None else hk_maps_cost)
    if menu is None:
        menu = steps(closing=closing,gauge=gauge)
    if any(e and d<10 for d,_,_,e,_,_ in menu):
        raise ValueError("path levels assume a factor of at least ten")
    sizes = [limit]
    while shared and sizes[-1] > 1:
        sizes.append(ceil(sizes[-1], 10))
    out = [None]*len(sizes)
    for k in reversed(range(len(sizes))):
        alpha, beta = path_weights(k,charges)
        unit = w*alpha
        converted = real[k].value if real else None
        deeper = out[k+1].value if k+1 < len(sizes) else None
        f, path = array("Q", [0]), array("h", [0])
        # r0-4e isolated calls and e paths, each with q descendants.
        rates = [(d, r, unit*a, code, e*q, unit*rebate)
                 for code, (d,r,a,e,q,rebate) in enumerate(menu,2)]
        for n in range(1, sizes[k]+1):
            best, key = (unit*(2*w*n-1)+beta*w*w*n)*n*n, 0
            if converted is not None:
                cost = 3*converted[n]+alpha*(4 if encoded else 5)*n*n
                if encoded or cost < best:
                    best, key = cost, 1
            if n > 1:
                x, y, h = (n+2)//3, (n+1)//2, (n+5)//6
                hk = 15*(f[x]+4*f[h])+unit*(inputs*x*y+(outputs+15)*x*x)
                if hk < best:
                    best, key = hk, -1
                for d, r, a, code, count, rebate in rates:
                    v = (n-1)//d+1
                    sub = f[v]
                    price = r*sub+a*v*v
                    if price < best:
                        best, key = price, code
                    if count and shared:
                        price += count*(deeper[v]-4*sub)-rebate*v*v
                        if price < best:
                            best, key = price, code+len(menu)
            if best < f[-1]:
                raise ArithmeticError(("nonmonotone table", w, k, n))
            f.append(best)
            path.append(key)
        out[k] = Prices(w, f, path)
    return out


def build(limit):
    """Original reference, shorter independent maps, and shared path plans."""
    old, plain, joint = {}, {}, {}
    for name in ("real", "cartesian", "encoded"):
        opt = dict(encoded=name == "encoded")
        old[name] = prices(limit, real=old.get("real"), four=REWEIGHTED, **opt)
        plain[name] = tables(limit, plain.get("real"), shared=False, **opt)
        joint[name] = tables(limit, joint.get("real"), **opt)
        if not all(a >= b >= c > 0 for a,b,c in zip(
                old[name].value[1:], plain[name][0].value[1:],
                joint[name][0].value[1:], strict=True)):
            raise ArithmeticError("nested prices")
    return old, plain, joint


def endpoints(t):
    """One table for each input field, always Cartesian at the interface."""
    def first(x):
        return x if isinstance(x, Prices) else x[0]
    return (first(t["real"]), exterior(first(t["cartesian"]), first(t["encoded"])))


def expand(t, name, n, k=0, *, closing=False, gauge=False, charges=(1,1)):
    """Recover (operations, real products) without the weighted recurrence."""
    tab = t[name][k]
    w, code = tab.width, tab.path[n]
    if code == 0:
        c, r = w*(2*w*n-1)*n*n, w*w*n**3
    elif code == 1:
        c, r = expand(t, "real", n, k, closing=closing, gauge=gauge, charges=charges)
        c, r = 3*c+(4 if name == "encoded" else 5)*n*n, 3*r
    elif code == -1:
        x, y, h = ceil(n, 3), ceil(n, 2), ceil(n, 6)
        a, b = expand(t, name, x, k, closing=closing, gauge=gauge, charges=charges)
        g, l = expand(t, name, h, k, closing=closing, gauge=gauge, charges=charges)
        c = 15*(a+4*g+w*x*x)+w*((22 if closing else 34)*x*y+21*x*x)
        r = 15*(b+4*l)
    else:
        used, index = divmod(code-2, len(BASES))
        d, rank, maps, base, j = BASES[index]
        e = 0
        if base >= 10:
            e = used*path_shear.paths(base)
            maps -= 4**j*(path_shear.saving(base)+boundary_origin.saving(base))
            if closing:
                maps -= 4**j*(22*(base//2)+86)
                if gauge:
                    maps -= 4**j*(2*base-1)
        if base == 4 and closing:
            from four_left import MAPS
            maps -= 4**j*(REWEIGHTED-MAPS)
        v, q = ceil(n, d), 7**j
        u = v*2**j
        extra = 4*w*(q*v*v-u*u)
        total = rank//q
        c, r = w*maps*v*v-total*extra, 0
        if total > 4*e:
            a, b = expand(t, name, v, k, closing=closing, gauge=gauge, charges=charges)
            c += (total-4*e)*(q*a+extra)
            r += (total-4*e)*q*b
        if e:
            a, b = expand(t, name, v, k+1, closing=closing, gauge=gauge, charges=charges)
            full, products = q*a+extra, q*b
            saving = full-2*products+w*u*u
            c += e*(4*full-saving)
            r += 4*e*products
    alpha,beta = path_weights(k,charges)
    if not (0 < r <= c and alpha*c+beta*r == tab.value[n]):
        raise ArithmeticError(("plan expansion", name, n, k))
    return c, r


def bill(t, field, n, result):
    """Independently re-expand a complete priced plan, including its border."""
    cost, s, b = result
    def at(n):
        if field == "real":
            return expand(t, "real", n)
        c, r = expand(t, "encoded", n)
        return min(expand(t, "cartesian", n), (c+9*n*n, r))
    c, r = at(s)
    if b:
        tc, tr = at(b)
        w = 1 if field == "real" else 2
        c += w*n*n
        for i, j, l in ((n,n-s,n), (n-s,s,n), (s,s,n-s)):
            boxes = ceil(i,b)*ceil(l,b)
            count = ceil(j,b)
            c += boxes*(count*tc+(count-1)*w*b*b)
            r += boxes*count*tr
    if c != cost:
        raise ArithmeticError(("border expansion", field, s, b))
    return r
