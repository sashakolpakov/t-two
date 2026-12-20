"""Batching and paired block products on exact, shared recursive prices.

The grid entries absorb transported order-two factors. Endpoint and direct
evaluation use the same entries but different searches over core schedules.
"""
from array import array
from dataclasses import dataclass
from functools import cache
from itertools import chain

import cycle_eight
import marked_grid
from batch_only import BASES, covers, density, TAIL
from broad_prices import INF, MAX, grouped, rectangle_prices, tail
from eisenstein import exterior
from four_maps import REWEIGHTED
from live_fibres import compact
from section_total import ceil
from transported import coefficients, prices
from weighted_cover import Prices, rim_minimum

METHODS = (1, 12, 14, 23, 24)


def entries(p):
    """q, R, sum of forward maps, test transpose, description."""
    if p == 1:
        for t in range(4, 65):
            r, l, m, z = cycle_eight.cost(t)
            yield 2*t*t, r, l+m, z, ("cycle", t, 0)
    elif p in (12, 14):
        for t in range(4, 43):
            for colors in (1, 2):
                q, r, l, m, z = marked_grid.special(p, t, colors)
                yield q, r, l+m, z, (p, t, -colors)
            for a in range(min(t-2, 3)+1):
                q, r, l, m, z = marked_grid.cost(p, t, a)
                yield q, r, l+m, z, (p, t, a)
    else:
        for method in ((24, "centered") if p == 24 else (23,)):
            for t in range(4, 43):
                _, r, linear = compact(method, t)
                yield t**3, r, linear, 0, (method, t, 0)


@cache
def catalog(p):
    records = []
    for q, r, ab, z, tag in entries(p):
        for j in range(5):
            scale = 4**j
            extra = (7**j-scale)*2*r
            change = j*scale*p*q*q//4
            records.append((q*2**j, r*7**j, ab*scale+extra+2*change,
                            z*scale+extra+change, (*tag, j)))
    return records


def squares(p, n, f, w):
    """Exact suffix minimum of step functions with endpoints q*k."""
    z = array("Q", [INF])*(n+1)
    for q, r, ab, out, _ in catalog(p):
        a = w*(ab+out)
        for k in range(1, ceil(n, q)+1):
            m = min(n, q*k)
            z[m] = min(z[m], r*f[k]+a*k*k)
    for v in range(n-1, 0, -1):
        z[v] = min(z[v], z[v+1])
    return z


@cache
def rectangular_catalog(p):
    records = [(q, q, r, ab, z, tag) for q, r, ab, z, tag in catalog(p)]
    if p in (12, 14):
        for t in range(4, 43):
            q, inner, r, l, m, z = marked_grid.rectangular(p, t)
            records.append((q, inner, r, l+m, z, (p, t, "inner", 0)))
    return records


def rect_price(mode, record, n):
    q, inner, r, ab, out, _ = record
    i, j = ceil(n, 3*q), ceil(n, 2*inner)
    return r*rectangle_prices(i, j)[mode]+(1+(mode != 0))*(ab*i*j+out*i*i)


def rectangles(n, p, mode):
    rect = array("Q", [INF])*(n+1)
    for record in rectangular_catalog(p):
        q, inner = record[:2]
        for i in chain(range(2*inner, n, 2*inner), range(3*q, n, 3*q), (n,)):
            rect[i] = min(rect[i], rect_price(mode, record, i))
    for i in range(n-1, 0, -1):
        rect[i] = min(rect[i], rect[i+1])
    return rect


def sweep(n, mode, f, real):
    """Optionally use one grid stage at the outer node."""
    w = 1+(mode != 0)
    z = f[:]
    new = squares(1, n, f, w)
    new[0] = 0
    one = rectangles(n, 1, mode)
    for p in METHODS[1:]:
        grid = squares(p, ceil(n, 3), f, w)
        for d, r, a, _, _ in BASES:
            if r+1 < p:
                continue
            for v in range(1, ceil(n, d)+1):
                if grid[v] >= p*f[v]:
                    continue
                price = w*a*v*v+grouped(r, p, grid[v], f[v])
                i = min(n, d*v)
                z[i] = min(z[i], price)
        if p > 14:
            continue
        rect = rectangles(n, p, mode)
        if mode:
            pair = squares(p, ceil(n, 2), real, 1)
        for i in range(n, 0, -1):
            x, y, h = ceil(i, 3), ceil(i, 2), ceil(i, 6)
            outside = w*(34*x*y+21*x*x)+(15-p)*(f[x]+4*f[h]+w*x*x)
            z[i] = min(z[i], rect[i]+outside)
            exterior_maps = w*(34*x*y+21*x*x)
            new[i] = min(new[i], exterior_maps+min(15*one[i], rect[i]+(15-p)*one[i]))
            if mode:
                extra = (14-p)*real[y]+30*y*y+real[i]+(5-(mode == 2))*i*i
                z[i] = min(z[i], pair[y]+extra)
    for i in range(n-1, 0, -1):
        z[i] = min(z[i], z[i+1])
    for i in range(n-1, 0, -1):
        new[i] = min(new[i], new[i+1])
    return z, new


def recurse(z, mode, real_core):
    """Allow ordinary steps above a grid. The point prices remain fixed."""
    w = 1+(mode != 0)
    rates = [(d, r, w*a) for d, r, a, _, _ in BASES]
    for i in range(2, len(z)):
        best = z[i]
        if mode:
            best = min(best, 3*real_core[i]+(5-(mode == 2))*i*i)
        for d, r, a in rates:
            v = (i-1)//d+1
            value = r*z[v]+a*v*v
            if value < best:
                best = value
        x, y, h = ceil(i, 3), ceil(i, 2), ceil(i, 6)
        z[i] = min(best, 15*(z[x]+4*z[h])+w*(34*x*y+36*x*x))
        if z[i] < z[i-1]:
            raise ArithmeticError("nonmonotone core")


@dataclass
class Costs:
    table: Prices
    control: array
    candidate: array


def prepare(mode, real=None, n=MAX):
    table = prices(n, True, 4, real.table if real else None, mode == 2, four=REWEIGHTED)
    control, z = sweep(n, mode, table.value, real.table.value if real else table.value)
    for i in range(1, n+1):
        z[i] = min(z[i], control[i])
    recurse(z, mode, real.candidate if real else None)
    recurse(control, mode, real.control if real else None)
    if any(not 0 < z[i] <= control[i] <= table.value[i] for i in range(1, n+1)):
        raise ArithmeticError("lost a recursive option")
    return Costs(table, control, z)


def converted(d, e):
    def both(a, b):
        return array("Q", (min(v, b[n]+9*n*n) for n, v in enumerate(a)))
    return Costs(exterior(d.table, e.table), both(d.control, e.control),
                 both(d.candidate, e.candidate))


def literal(mode, p, rec, i, h):
    """Price an i by h by i point using each transported factor separately."""
    q, r, ab, out, (method, t, a, j) = rec
    w = 1+(mode != 0)
    if p == 1:
        raw = cycle_eight.cost(t)
        u = 2*t*t
    elif p in (12, 14):
        if a < 0:
            u, *raw = marked_grid.special(p, t, -a)
        else:
            u, *raw = marked_grid.cost(p, t, a)
    else:
        _, points, total = compact(method, t)
        u, raw = t**3, (points, total, 0, 0)
    points, l, m, z = raw
    digit = w*((l+m)*i*h+z*i*i)
    outside = sum(p*w*(2*i*h+i*i)*u*u*4**(j-1) for _ in range(j))
    inside = sum(w*(6*i*h+6*i*i)*7**a*4**(j-1-a) for a in range(j))
    direct = digit*4**j+outside+points*inside
    if (q != u*2**j or r != points*7**j or direct != w*(ab*i*h+out*i*i)):
        raise ArithmeticError("basis transport charge")
    return direct


def check_maps():
    coefficients()
    for p in METHODS:
        for rec in catalog(p):
            for mode in (0, 2):
                literal(mode, p, rec, 3, 5 if p in (1, 12, 14) else 3)


def direct(n, mode, tables, cycle):
    """Reconstruct the winning plan independently of the endpoint sweep."""
    w = 1+(mode != 0)
    table = tables[mode]
    def prices_for(data):
        return data.candidate if cycle else data.control

    f = table.table.value
    real = tables[0].table.value
    z = prices_for(table)
    target = z[n]
    if f[n] == target:
        return "plain"
    if mode and 3*prices_for(tables[0])[n]+(5-(mode == 2))*n*n == target:
        return "3M/"+direct(n, 0, tables, cycle)
    x, y, h = ceil(n, 3), ceil(n, 2), ceil(n, 6)
    if 15*(z[x]+4*z[h])+w*(34*x*y+36*x*x) == target:
        parts = [direct(v, mode, tables, cycle) for v in (x, h)]
        return "HK/"+"+".join(parts)
    for d, r, a, base, levels in BASES:
        v = ceil(n, d)
        if r*z[v]+w*a*v*v == target:
            return f"{base}x2^{levels}/"+direct(v, mode, tables, cycle)

    @cache
    def square(p, v, use_real=False):
        point = real if use_real else f
        width = 1 if use_real else w
        return min((r*point[k]+width*(ab+out)*k*k, str(tag), k)
                   for q, r, ab, out, tag in catalog(p) for k in [ceil(v, q)])
    if cycle:
        price, tag, k = square(1, n)
        if price == target:
            return f"{tag}/{k}"
        one, label = min((rect_price(mode, rec, n), str(rec[-1])) for rec in rectangular_catalog(1))
        if w*(34*x*y+21*x*x)+15*one == target:
            return f"rect-all/{label}"
    for p in METHODS[1:]:
        for d, r, a, base, levels in BASES:
            if r+1 < p:
                continue
            v = ceil(n, d)
            price, tag, k = square(p, v)
            if w*a*v*v+grouped(r, p, price, f[v]) == target:
                return f"{base}x2^{levels}/{tag}/{k}"
        if p > 14:
            continue
        if mode:
            price, tag, k = square(p, y, True)
            extra = (14-p)*real[y]+30*y*y+real[n]+(5-(mode == 2))*n*n
            if price+extra == target:
                return f"pair/{tag}/{k}"
        extra = w*(34*x*y+21*x*x)+(15-p)*(f[x]+4*f[h]+w*x*x)
        for record in rectangular_catalog(p):
            q, inner, r, ab, out, tag = record
            i, j = ceil(x, q), ceil(y, inner)
            point = rectangle_prices(i, j)[mode]
            if r*point+w*(ab*i*j+out*i*i)+extra == target:
                return f"rect/{tag}/{i}x{j}"
            if cycle and (r*point+w*(ab*i*j+out*i*i+34*x*y+21*x*x)
                          +(15-p)*one == target):
                return f"rect/{tag}/{i}x{j}+{label}"
    raise ArithmeticError(f"no reconstruction at {(n, mode, cycle)}")


# Same reference and large-order proof as batch_only.py.
BANDS = {1: ((44168, 10), (50431, 100)),
         2: ((26661, 10), (38102, 100), (38645, 200), (50191, 300), (50439, 400))}
SAMPLES = (1024, 1536, 2048, 3072, 4096, 4608, 6144, 7168, 8192, 9728, 10000,
           12288, 14848, 16384, 19456, 21504, 22016, 24576, 25088, 29184, 32256, 32768,
           33280, 38912, 40960, 44032, 45056, 49152, 50400, 59319, 65536)


def bridge(f):
    """Cover real multiples of 4096 between the 1% and 4% bands."""
    for n, (d, p, t, j) in zip(range(MAX, 98304, 4096), (
            (4, 24, 14, 0), (4, 24, 13, 0), (4, 24, 11, 1), (4, 24, 13, 0),
            (4, 24, 12, 1), (24, 14, 8, 0), (22, 14, 8, 0), (4, 24, 15, 0)
            ), strict=True):
        _, rank, a, _, _ = next(row for row in BASES if row[3:] == (d, 0))
        q, r, ab, z, _ = next(row for row in catalog(p) if row[-1] == (p, t, 0, j))
        v = ceil(n, d)
        k = ceil(v, q)
        one = r*f[k]+(ab+z)*k*k
        bill = grouped(rank, p, one, f[v])+a*v*v
        # bill <= 0.96*(4.5*n^(913/331)-8*n^2).
        if (200*bill+192*8*n*n)**331 > (96*9)**331*n**913:
            raise ArithmeticError(f"alignment gap at {n}")
        print("bridge", n, d, p, t, j, k, bill)


def verify(c):
    f, z = c.table.value, c.candidate
    w = c.table.width
    if any(not (0 < z[n] <= f[n] and f[n-1] <= f[n] and z[n-1] <= z[n])
           for n in range(1, MAX+1)):
        raise ArithmeticError("core bounds")
    if not (TAIL[w][0][0] == MAX and TAIL[w][0][2] >= BANDS[w][-1][1]
            and TAIL[1][1][0] == 98304 and TAIL[1][1][2] >= 400
            and TAIL[2][0][2] >= 309):
        raise ArithmeticError("tail bound changed")
    p = density(f)
    for n in range(BANDS[w][0][0], MAX):
        bp = max(bp for start, bp in BANDS[w] if n >= start)
        if not covers(n, f, z, p, bp):
            raise ArithmeticError(f"gap in all-order estimate at {w,n,bp}")
    print(w, "all intervening integer sizes verified", BANDS[w], flush=True)
    ties = []
    for n in range(1536, MAX, 512):
        bp = (17 if w == 1 else 6)
        if n % 1024 == 0:
            bp = 20 if w == 1 else 6
        if n % 2048 == 0:
            bp = 100 if w == 1 else 250
        if n % 4096 == 0 or n == 2048:
            bp = (375 if n == 2048 else 388) if w == 1 else 309
        if not covers(n, f, z, p, bp):
            old, new = (rim_minimum(c.table, n, arr)[0] for arr in (f, z))
            if old == new:
                ties.append(n)
            elif 10000*(old-new) < bp*old:
                raise ArithmeticError(f"gap at {w,n,bp,old,new}")
    if ties != ([33280] if w == 1 else [25088]):
        raise ArithmeticError(f"unexpected ties at {w,ties}")
    print(w, "multiples of 512 verified below", MAX, "ties", ties, flush=True)
    if w == 1:
        bridge(f)


def sample(c, tables, n):
    w = c.table.width
    old = rim_minimum(c.table, n)[0]
    values = [old]
    plans = []
    for cycle in (False, True):
        arr = c.candidate if cycle else c.control
        bill, s, b = rim_minimum(c.table, n, arr)
        mode = 0
        if w == 2:
            plain = tables[1].candidate if cycle else tables[1].control
            mode = 1 if arr[s] == plain[s] else 2
        specific = tables[mode].candidate if cycle else tables[mode].control
        if specific[s]+(9*s*s if mode == 2 else 0) != arr[s]:
            raise ArithmeticError("exterior conversion")
        plan = direct(s, mode, tables, cycle)
        plans.append(f"{s}:{b}:{mode}:{plan}")
        values.append(bill)
    x, y, z = values
    if not x >= y >= z:
        raise ArithmeticError("loss of a common option")
    print("sample", w, n, x, y, z, f"{(x-z)/x:.6%}", f"{(y-z)/y:.6%}",
          *plans, sep="\t", flush=True)


def main(samples):
    cycle_eight.check_pairs()
    marked_grid.check()
    check_maps()
    tail(compact)
    real = prepare(0)
    verify(real)
    for n in samples:
        sample(real, [real], n)
    tables = [real, prepare(1, real), prepare(2, real)]
    complex_prices = converted(*tables[1:])
    verify(complex_prices)
    for n in samples:
        sample(complex_prices, tables, n)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="include sample orders")
    parser.add_argument("order", nargs="*", type=int, help="extra orders up to 65536")
    args = parser.parse_args()
    if any(n < 1 or n > MAX for n in args.order):
        parser.error("orders must lie in [1,65536]")
    main(sorted(set(args.order).union(SAMPLES if args.report else ())))
