"""Batching and paired block products on exact, shared recursive prices.

The grid entries absorb transported order-two factors. Endpoint and direct
evaluation use the same entries but different searches over core schedules.
"""
from array import array
from dataclasses import dataclass
from functools import cache
from itertools import chain

import cycle_eight
import cycle_projection
import cycle_shift
import five_triples
import marked_grid
import partial_lanes
import six_panels
from batch_only import BASES, covers, density, TAIL
from broad_prices import INF, MAX, grouped, rectangle_prices, tail
from eisenstein import exterior
from four_maps import REWEIGHTED
from live_fibres import compact
from mixed_groups import Groups
from section_total import ceil
from transported import coefficients, prices
from triple_sharing import EXTRA
from weighted_cover import Prices, rim_minimum

METHODS = (1, 12, 14, 23, 24)


def entries(p):
    """q, R, sum of forward maps, test transpose, description."""
    if p == 1:
        for t in range(4, 65):
            r, l, m, z = cycle_eight.cost(t)
            yield 2*t*t, r, l+m, z, ("cycle", t, 0)
            if t % 2:
                r, l, m, z = cycle_shift.cost(t)
                yield 2*t*t, r, l+m, z, ("shift", t, 0)
            for a in range(1, 6):
                for b in range(a, min(10, t-1-a)+1):
                    if a+b < t-1:
                        q, r, l, m, z = cycle_projection.cost(t, a, b)
                    elif t % 2:
                        continue
                    else:
                        q, r, l, m, z = partial_lanes.cut(t, a, b)
                    yield q, r, l+m, z, ("cut", t, (a,b))
    elif p in (12, 14):
        for t in range(4, 43):
            if p == 14:
                q, r, l, m, z = marked_grid.hybrid(t)
                yield q, r, l+m, z, (p, t, "hybrid")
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


def squares(p, n, f, w, menu=None):
    """Exact suffix minimum of step functions with endpoints q*k."""
    z = array("Q", [INF])*(n+1)
    for q, r, ab, out, _ in (catalog if menu is None else menu.catalog)(p):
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
    points = r*rectangle_prices(i, j)[mode]
    return points+(1+(mode != 0))*(ab*i*j+out*i*i)


def lane_price(mode, record, n):
    """Only change the last contracted coordinate of the unmarked grid."""
    q, _, _, ab, out, (_, t, _, j) = record
    i, h = ceil(n, 3*q), ceil(n, 2*q)
    m = partial_lanes.last(t, ceil(n-2*(h-1)*q, 2**(j+1)))
    if m == t or h == 1:
        return INF
    point = partial_lanes.partial_point(t, m, j, i, h, mode)
    return point+(1+(mode != 0))*(ab*i*h+out*i*i)


def rectangles(n, p, mode, menu=None):
    rect = array("Q", [INF])*(n+1)
    for record in (rectangular_catalog if menu is None else menu.rectangular_catalog)(p):
        q, inner = record[:2]
        for i in chain(range(2*inner, n, 2*inner), range(3*q, n, 3*q), (n,)):
            rect[i] = min(rect[i], rect_price(mode, record, i))
        method, t, a, _ = record[-1]
        if method == 14 and a == 0:
            extra = range(416*(q//512), n, 2*q) if t == 8 else ()
            for i in chain(range(2*(q//t), n, 2*(q//t)), range(3*q, n, 3*q), extra, (n,)):
                rect[i] = min(rect[i], lane_price(mode, record, i))
    for i in range(n-1, 0, -1):
        rect[i] = min(rect[i], rect[i+1])
    return rect


def group_sweep(n, f, w, grids, single, control, cycle, menu=None):
    """Price arbitrary mixtures of disjoint groups at a single square node."""
    steps = sorted(getattr(menu, "outer_steps", BASES))
    for v in range(1, ceil(n, 2)+1):
        half = ceil(v, 2)
        pair = grids[14][half]+30*w*half*half
        options = [(2, pair), *((p, prices[v]) for p, prices in grids.items())]
        groups = Groups(f[v], options)
        if groups.closed:
            # No group can improve even on ordinary single products.
            continue
        both = Groups(single[v], options) if single[v] < f[v] else groups
        area = w*v*v
        for d, r, a, _, _ in steps:
            if (v-1)*d >= n:
                break
            end = min(n, d*v)
            amount = a*area+groups.bill(r)
            control[end] = min(control[end], amount)
            if both is not groups:
                cycle[end] = min(cycle[end], a*area+both.bill(r))


@cache
def shared_catalog(p):
    """Charge three grids with only two evaluations of their left digit map."""
    if p not in (12, 14):
        raise ValueError("expected a projected grid")
    records = []
    for q, r, ab, out, tag in catalog(p):
        method, t, a, j = tag
        if a == "hybrid":
            _, points, left, _, _ = marked_grid.hybrid(t)
        elif a < 0:
            _, points, left, _, _ = marked_grid.special(p, t, -a)
        else:
            _, points, left, _, _ = marked_grid.cost(p, t, a)
        discount = (left-points)*4**j
        records.append((q, 3*r, 3*(ab+out)-discount, tag))
    return records


def shared_squares(p, n, f, w, menu=None):
    z = array("Q", [INF])*(n+1)
    for q, r, linear, _ in (shared_catalog if menu is None else menu.shared_catalog)(p):
        for k in range(1, ceil(n, q)+1):
            end = min(n, k*q)
            z[end] = min(z[end], r*f[k]+w*linear*k*k)
    for i in range(n-1, 0, -1):
        z[i] = min(z[i], z[i+1])
    return z


def share_outer(n, f, w, grids, single, z, new, menu=None):
    """One shared group with the remaining terms charged separately."""
    end = ceil(n, 4)
    outer = getattr(menu, "aligned_four", REWEIGHTED+EXTRA)
    a = shared_squares(12, end, f, w, menu)
    b = shared_squares(14, end, f, w, menu)
    for v in range(1, end+1):
        h = ceil(v, 2)
        pair = 90*w*h*h+b[h]
        four = min(2*pair, grids[12][v], grids[14][v], 12*f[v])
        body = min(b[v]+min(pair, 6*f[v]), a[v]+four)
        i = min(n, 4*v)
        z[i] = min(z[i], outer*w*v*v+body)
        if single[v] < f[v]:
            new[i] = min(new[i], outer*w*v*v+
                         min(b[v]+6*single[v], a[v]+12*single[v]))
        # The transformed order-five scheme has 14 disjoint triples.
        if (v-1)*5 < n:
            j = min(n, 5*v)
            options = [(2, grids[14][h]+30*w*h*h),
                       *((p, vec[v]) for p, vec in grids.items())]
            for one, arr in ((f[v], z), (single[v], new)):
                groups = Groups(one, options)
                val = min(a[v]+groups.bill(five_triples.RANK-36),
                          b[v]+groups.bill(five_triples.RANK-42))
                arr[j] = min(arr[j], five_triples.MAPS*w*v*v+val)


def sweep(n, mode, f, real, *, menu=None):
    """Optionally use one grid stage at the outer node."""
    w = 1+(mode != 0)
    z = f[:]
    new = squares(1, n, f, w, menu)
    new[0] = 0
    inputs = getattr(menu, 'hk_inputs', 34)
    one = rectangles(n, 1, mode, menu)
    grids = {p: squares(p, ceil(n, 2), f, w, menu) for p in METHODS[1:]}
    # Reserve the actual cycle prices until all mixed square groups are priced.
    single = array("Q", (min(x,y) for x,y in zip(f,new)))
    group_sweep(n, f, w, grids, single, z, new, menu)
    share_outer(n, f, w, grids, single, z, new, menu)
    if hasattr(menu, "aligned_splits"):
        menu.aligned_splits(n, f, w, new)
    del grids, single
    for p in (12, 14):
        rect = rectangles(n, p, mode, menu)
        if mode:
            pair = squares(p, ceil(n, 2), real, 1, menu)
        for i in range(n, 0, -1):
            x, y, h = ceil(i, 3), ceil(i, 2), ceil(i, 6)
            outside = w*(inputs*x*y+21*x*x)+(15-p)*(f[x]+4*f[h]+w*x*x)
            z[i] = min(z[i], rect[i]+outside)
            exterior_maps = w*(inputs*x*y+21*x*x)
            new[i] = min(new[i], exterior_maps+min(15*one[i], rect[i]+(15-p)*one[i]))
            if mode:
                extra = (14-p)*real[y]+30*y*y+real[i]+(5-(mode == 2))*i*i
                z[i] = min(z[i], pair[y]+extra)
    for i in range(n-1, 0, -1):
        z[i] = min(z[i], z[i+1])
    for i in range(n-1, 0, -1):
        new[i] = min(new[i], new[i+1])
    return z, new


def recurse(z, mode, real_core, *, menu=None):
    """Allow ordinary steps above a grid. The point prices remain fixed."""
    w = 1+(mode != 0)
    inputs = getattr(menu, "hk_inputs", 34)
    rates = [(d, r, w*a) for d, r, a, _, _ in getattr(menu, "outer_steps", BASES)]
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
        z[i] = min(best, 15*(z[x]+4*z[h])+w*(inputs*x*y+36*x*x))
        if z[i] < z[i-1]:
            raise ArithmeticError("nonmonotone core")


@dataclass
class Costs:
    table: Prices
    control: array
    candidate: array
    encoded: "Costs | None" = None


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
                 both(d.candidate, e.candidate), e)


def literal(mode, p, rec, i, h):
    """Price an i by h by i point using each transported factor separately."""
    q, r, ab, out, (method, t, a, j) = rec
    w = 1+(mode != 0)
    if p == 1:
        if method == "cut":
            if sum(a) == t-1:
                u, *raw = partial_lanes.cut(t, *a)
            else:
                u, *raw = cycle_projection.cost(t, *a)
        else:
            raw = cycle_shift.cost(t) if method == "shift" else cycle_eight.cost(t)
            u = 2*t*t
    elif p in (12, 14):
        if a == "hybrid":
            u, *raw = marked_grid.hybrid(t)
        elif a < 0:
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
    def together(p, v):
        return min((r*f[k]+w*linear*k*k, f"shared{tag}/{k}")
                   for q, r, linear, tag in shared_catalog(p) for k in [ceil(v, q)])
    v = ceil(n, 4)
    half = ceil(v, 2)
    price, small = together(14, half)
    pair = price+90*w*half*half
    pair_name = "split/"+small
    extra = (REWEIGHTED+EXTRA)*w*v*v
    for p in (14, 12):
        charge, tag = together(p, v)
        if p == 14:
            rest = [(pair, pair_name), (6*f[v], "6*plain")]
        else:
            rest = [(2*pair, "2*"+pair_name), (12*f[v], "12*plain")]
            for size in (12, 14):
                bill, label2, k = square(size, v)
                rest.append((bill, f"{label2}/{k}"))
        if cycle:
            amount, item, size = square(1, v)
            count = 48-3*p
            rest.append((amount*count, f"{count}*{item}/{size}"))
        for value, more in rest:
            if extra+charge+value == target:
                return "4/"+tag+"+"+more
    for p in (12, 14):
        if mode:
            price, tag, k = square(p, y, True)
            extra = (14-p)*real[y]+30*y*y+real[n]+(5-(mode == 2))*n*n
            if price+extra == target:
                return f"pair/{tag}/{k}"
        extra = w*(34*x*y+21*x*x)+(15-p)*(f[x]+4*f[h]+w*x*x)
        for record in rectangular_catalog(p):
            q, inner, r, ab, out, tag = record
            i, j = ceil(x, q), ceil(y, inner)
            if p == 14 and tag[2] == 0:
                t, depth = tag[1], tag[3]
                m = partial_lanes.last(t, ceil(y-(j-1)*q, 2**depth))
                if j > 1 and m != t:
                    live = partial_lanes.retained(t, m)*7**depth
                    def simple(h):
                        base = (2*h-1)*i*i
                        return base if not mode else 3*base+2*i*h+(4-mode)*i*i
                    price = r*simple(j)-(r-live)*(simple(j)-simple(j-1))
                    price += literal(mode, p, (q,r,ab,out,tag), i, j)
                    name = f"partial(14,{t},{m},{depth})/{i}x{j}"
                    if price+extra == target:
                        return name
                    if cycle and price+w*(34*x*y+21*x*x)+one == target:
                        return f"{name}+{label}"
            point = rectangle_prices(i, j)[mode]
            if r*point+w*(ab*i*j+out*i*i)+extra == target:
                return f"rect/{tag}/{i}x{j}"
            if cycle and (r*point+w*(ab*i*j+out*i*i+34*x*y+21*x*x)
                          +(15-p)*one == target):
                return f"rect/{tag}/{i}x{j}+{label}"
    for d, r, a, base, levels in BASES:
        v = ceil(n, d)
        half = ceil(v, 2)
        single = (f[v], "plain", 0)
        if cycle:
            single = min(single, square(1, v))
        packed = {p: square(p, v) for p in METHODS[1:]}
        price, pair_tag, pair_k = square(14, half)
        packed[2] = (price+30*w*half*half, "two/"+pair_tag, pair_k)
        groups = Groups(single[0], [(p,c[0]) for p,c in packed.items()])
        cases = [(w*a*v*v, r, f"{base}x2^{levels}/")]
        if d == 5:
            for p in (12, 14):
                shared, label = together(p, v)
                cases.append((w*five_triples.MAPS*v*v+shared, r-3*p, "5/"+label+"+"))
        for price, remain, prefix in cases:
            if price+groups.bill(remain) != target:
                continue
            terms = []
            for p, copies in groups.plan(remain):
                _, tag, k = single if p == 1 else packed[p]
                terms.append(f"{copies}*{tag}/{k}" if k else f"{copies}*{tag}")
            return prefix+"+".join(terms)
    raise ArithmeticError(f"no reconstruction at {(n, mode, cycle)}")


# Same reference and large-order proof as batch_only.py.
BANDS = {1: ((3686, 1), (33619, 10), (38644, 100)),
         2: ((15514, 1), (16647, 10), (25214, 100), (38642, 200), (38665, 300), (50419, 400))}
COMMON_TIES = (1664, 1920, 2176, 2432, 2816, 2944, 3328)
TIES = {1: COMMON_TIES, 2: COMMON_TIES}
SAMPLES = (1024, 1536, 1664, 1792, 1920, 2048, 2176, 2432, 2816, 2944, 3072,
           3328, 3456, 3685, 3686, 3687, 3688, 4096, 4608, 5952, 5956, 6144, 7168, 8192,
           9728, 9828, 9856, 10000, 11392, 12288, 13312, 14848, 15497, 15504, 15513,
           15514, 15552, 15561, 16384, 16640, 16646, 16647, 16768, 19456, 21504, 22016, 24576,
           25088, 25089, 25153, 25200, 25205, 25206, 25209, 25214, 25223, 29184, 32256, 32500,
           32768, 33280, 33536, 33600, 33645, 38644, 38912, 40960, 44032, 45056, 49152,
           50400, 59319, 65536)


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


def cycle_rim(c, n):
    """A single cycle for each of the three rim products, including conversion.

    A tile plan can use either field representation for each tile. Here
    convert each rectangular complex product separately and merge outside.
    """
    w = c.table.width
    best = (c.candidate[n], n, 0)
    for t in range(4, 41):
        q = 2*t*t
        if 8*q > n:
            break
        r, l, m, z = cycle_eight.cost(t)
        a = ceil(n, q)
        for u in range(1, min(4, n//(8*q))+1):
            s = n-u*q
            b = a-u
            # Sum the three point shapes (a,u,a), (u,b,a), (b,b,u).
            volume = u*(a*a+a*b+b*b)
            left = a*u+u*b+b*b
            right = u*a+b*a+b*u
            test = a*a+u*a+b*u
            point = 2*volume-test
            convert = 0
            if w == 2:
                point = 3*point+left+right+2*test
                # Convert the actual operands before padding and decode after trimming.
                convert = 3*(n*n+s*s+s*n+3*(n+s)*(n-s))
            maps = w*(l*left+m*right+z*test)
            total = c.candidate[s]+r*point+maps+convert+w*n*n
            if total < best[0]:
                best = (total, s, f"cycle({t},{u})")
    return best


def panel_rim(c, n, cycle):
    """Use the same six-panel option in both grid menus."""
    arr = c.candidate if cycle else c.control
    w = c.table.width
    best = (arr[n], n, 0)
    for t in range(8, 25, 2):
        s = n-t*t
        if 8*t*t > n:
            break
        core = arr[s]
        if w == 2:
            enc = c.encoded.candidate if cycle else c.encoded.control
            core = enc[s]+9*n*n
        rim, _ = six_panels.border(n, s, w, t)
        total = core+rim
        if total < best[0]:
            best = (total, s, f"six({t})")
    return best


def optimized(c, n, cycle=True, reference=None):
    arr = c.candidate if cycle else c.control
    options = [rim_minimum(c.table, n, arr), panel_rim(c, n, cycle)]
    if cycle:
        options.append(cycle_rim(c, n))
    # Reuse the exact tiled border of the reference with a new grid on its core.
    if reference is not None and reference[1] < n:
        old, inner, tile = reference
        rim = old-c.table.value[inner]
        grids = [panel_rim(c, inner, cycle)]
        if cycle:
            grids.append(cycle_rim(c, inner))
        for cost, s, tag in grids:
            if tag:
                options.append((cost+rim, s, f"{tag}+rim({inner},{tile})"))
    return min(options, key=lambda plan: plan[0])


def border_bound(c, n):
    """Fallback upper bound using a cycle border or a tile as wide as the border."""
    f, g, w = c.table.value, c.candidate, c.table.width
    best = min(cycle_rim(c, n)[0], panel_rim(c, n, True)[0])
    for h in range(1, n//8+1):
        a = ceil(n, h)
        products = 3*a*a-3*a+1
        merges = 2*a*a-5*a+2
        best = min(best, g[n-h]+products*f[h]+w*(merges*h*h+n*n))
    return best


def target(n, w):
    if n % 4096 == 0 or n == 2048:
        return 375 if n == 2048 and w == 1 else 400
    if n % 2048 == 0:
        return 100 if w == 1 else 300
    if n % 1024 == 0:
        return (30 if n < 4096 else 100) if w == 1 else 57
    if n % 512 == 0:
        return (17 if n < 3584 else 59) if w == 1 else (15 if n < 3584 else 36)
    if n < 3456:
        return 1
    return (23 if n % 256 == 0 else 9) if w == 1 else 3


def verify(c):
    f, z = c.table.value, c.candidate
    w = c.table.width
    if any(not (0 < z[n] <= f[n] and f[n-1] <= f[n] and z[n-1] <= z[n])
           for n in range(1, MAX+1)):
        raise ArithmeticError("core bounds")
    if not (TAIL[w][0][0] == MAX and TAIL[w][0][2] >= BANDS[w][-1][1]
            and TAIL[1][1][0] == 98304 and TAIL[1][1][2] >= 400
            and TAIL[2][0][2] >= 400):
        raise ArithmeticError("tail bound changed")
    p = density(f)
    fallback = 0
    for n in range(BANDS[w][0][0], MAX):
        bp = max(bp for start, bp in BANDS[w] if n >= start)
        if not covers(n, f, z, p, bp):
            fallback += 1
            if not covers(n, f, z, p, bp, feasible=border_bound(c, n)):
                ref = rim_minimum(c.table, n)
                trial = optimized(c, n, reference=ref)
                if 10000*(ref[0]-trial[0]) < bp*ref[0]:
                    raise ArithmeticError(f"gap in all-order estimate at {w,n,bp,ref,trial}")
    print(w, "all integers verified", BANDS[w], "border fallback", fallback, flush=True)
    ties = []
    for n in range(1536, MAX, 128):
        bp = target(n, w)
        if not covers(n, f, z, p, bp):
            ref = rim_minimum(c.table, n)
            old, new = ref[0], optimized(c, n, reference=ref)[0]
            if n % 512 and new == old:
                ties.append(n)
            elif 10000*(old-new) < bp*old:
                raise ArithmeticError(f"gap at {w,n,bp,old,new}")
    if tuple(ties) != TIES[w]:
        raise ArithmeticError(f"update the reported ties at {w}: {ties}")
    print(w, "every multiple of 512 from 1536 below", MAX, "verified", flush=True)
    print(w, "other multiples of 128 tied", ties, flush=True)
    if w == 1:
        bridge(f)


def sample(c, tables, n):
    w = c.table.width
    ref = rim_minimum(c.table, n)
    old = ref[0]
    values = [old]
    plans = []
    for cycle in (False, True):
        arr = c.candidate if cycle else c.control
        bill, s, b = optimized(c, n, cycle, ref)
        mode = 0
        panels = str(b).startswith("six(")
        if w == 2:
            plain = tables[1].candidate if cycle else tables[1].control
            mode = 1 if not panels and arr[s] == plain[s] else 2
        specific = tables[mode].candidate if cycle else tables[mode].control
        if panels:
            name, _, extra = b.partition("+")
            side = ref[1] if extra else n
            outside = ref[0]-c.table.value[side] if extra else 0
            rim, _ = six_panels.border(side, s, w, int(name[4:-1]))
            if specific[s]+rim+9*(w-1)*side*side+outside != bill:
                raise ArithmeticError("panel conversion")
        elif specific[s]+(9*s*s if mode == 2 else 0) != arr[s]:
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
