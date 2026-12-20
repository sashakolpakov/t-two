"""Small-memory integer proof for the shared and reweighted LITA maps.

All reference and candidate tables optimize the same 35 square bases,
the rectangular branch, ordinary stopping and the optional outer rim.
"""
from array import array
from dataclasses import dataclass

from projected_grid import cost as projected
from practical_bases import LILLE, LITA
from weighted_lita import counts


K = 53
START = {"real": 225, "complex": 161, "direct": 97}
# Earliest onsets in the matched one-rim comparison for each claimed margin.
RIM_START = {"real": (228, 210), "complex": (165, 148), "direct": (100, 100)}
SCALE = 10**6
# Savings in parts per million before peeling a rim.
TARGETS = {"original": 11400, "shared": 190}


def menu(which, free=False):
    bases = {2: (7,15,0), 3: (23,92,0), **LILLE}
    if which == "original":
        bases.update(LITA)
    elif which in ("shared", "moved"):
        bases.update({d:counts(d, which == "moved") for d in LITA})
    else:
        raise ValueError("unknown cost convention")
    if len(bases) != 35:
        raise ArithmeticError("incomplete square menu")
    result = []
    for d, (r, a, s) in bases.items():
        price = a+(0 if free else s)
        if not (2 <= d <= 64 and 0 <= price <= K*(r-d*d)):
            raise ArithmeticError(f"insufficient induction constant at {d}")
        result.append((d, r, price))
    return result


@dataclass
class Prices:
    width: int
    value: array
    path: array

    def prefix(self, n):
        return {0:"classical", 1:"3M", -1:"HK"}.get(self.path[n], str(self.path[n]))


def build(which, model, limit, real=None, free=False):
    opts = menu(which, free)
    if model not in START or ((real is not None) != (model == "complex")):
        raise ValueError("conversion uses the matching real table")
    w = 1 if model == "real" else 2
    f = array("Q", [0])
    path = array("b", [0])
    for n in range(1, limit+1):
        best, step = w*(2*w*n-1)*n*n, 0
        if real is not None:
            three = 3*real.value[n]+5*n*n
            if three < best:
                best, step = three, 1
        if n > 1:
            for d, r, linear in opts:
                m = (n-1)//d+1
                c = r*f[m]+w*linear*m*m
                if c < best:
                    best, step = c, d
            x, y, h = (n+2)//3, (n+1)//2, (n+5)//6
            hk = 15*(f[x]+4*f[h])+w*(34*x*y+36*x*x)
            if hk < best:
                best, step = hk, -1
        if best < f[-1]:
            raise ArithmeticError("nonmonotone optimum")
        f.append(best)
        path.append(step)
    return Prices(w, f, path)


def check_growth(f):
    # 7x <= 8y+7 is preserved under simultaneous ceiling division.
    for y in range(16, 64*16+1):
        x = (8*y)//7+1
        if 10*f[x] > 19*f[y]:
            raise ArithmeticError(f"growth bound failed at {x},{y}")


def verify_model(model, tables):
    start = START[model]
    end = 64*(start-1)
    moved = tables["moved"].value
    w = tables["moved"].width
    for which, ppm in TARGETS.items():
        ref = tables[which].value
        check_growth(ref)
        worst = (SCALE, 0)
        for n in range(start, end+1):
            margin = SCALE*(ref[n]-moved[n])
            potential = ref[n]+K*w*n*n
            if margin < ppm*potential:
                raise ArithmeticError(f"gap for {model} vs {which} at {n}")
            worst = min(worst, (margin//potential, n))
        print(f"{model} vs {which} over {start}..{end}, "
              f"minimum rounded down {worst[0]} ppm at {worst[1]}")
    first = RIM_START[model]
    stop = 8*(start-1)//7
    # Before the full core theorem applies, exhaust every split. The independent
    # direct calculation includes *all* tiles and checks the pruning logic.
    for n in range(min(first)-1, stop+1):
        if n < 1:
            raise ArithmeticError("invalid onset")
        result = {}
        for name, table in tables.items():
            answer = rim_minimum(table, n)[0]
            if answer != brute_force(table, n):
                raise ArithmeticError("rim minimum mismatch")
            result[name] = answer
        for (name,ppm), onset in zip(TARGETS.items(), first):
            ref = result[name]
            passed = 19*SCALE*(ref-result["moved"]) >= 10*ppm*ref
            if (n >= onset and not passed) or (n == onset-1 and passed):
                raise ArithmeticError(f"wrong onset for {model} against {name} at {n}")
            if name == "shared" and n == onset-1 and ref != result["moved"]:
                raise ArithmeticError("expected preceding tie")
    print(f"{model} matched rim verified through {stop}, onsets {first}")
    # All large-order inductions only use the proved scalar inequalities.
    if not (21*K >= 104 and K >= 5 and end >= 64 and end >= START["real"]):
        raise ArithmeticError("insufficient induction range")


def brute_force(table, n):
    """Enumerate the three boxes independently, without the area lower bound."""
    f, w = table.value, table.width
    best = f[n]
    for s in range((7*n+7)//8,n):
        for b in range(1,n+1):
            terms = 0
            for x,y,z in ((n,n-s,n), (n-s,s,n), (s,s,n-s)):
                i,j,l = ((v+b-1)//b for v in (x,y,z))
                terms += i*l*(j*f[b]+(j-1)*w*b*b)
            best = min(best, f[s]+terms+w*n*n)
    return best


def rim_minimum(table, n, core=None):
    """Exact minimum over the unpeeled price and all legal one-rim splits."""
    f, w = table.value, table.width
    g = f if core is None else core
    best = g[n], n, 0
    # A tile of side b costs at least F(b)/b^2 times the covered area,
    # multiplied by max(1,h/b). Round the lower bound down.
    area_cost = [0]*(n+1)
    minimum = SCALE*f[1]
    for b in range(1, n+1):
        minimum = min(minimum, SCALE*f[b]//(b**3))
        area_cost[b] = minimum*b
    minimum = SCALE*f[n]
    for b in range(n, 0, -1):
        minimum = min(minimum, SCALE*f[b]//(b*b))
        area_cost[b] = min(area_cost[b], minimum)

    for h in range(1, n//8+1):
        s = n-h
        area = n*n+n*s+s*s
        budget = best[0]-g[s]
        if area*area_cost[h] >= SCALE*budget:
            continue
        for b in range(1, n+1):
            u = (h-1)//b+1
            if u*f[b]*area >= budget*b*b:
                continue
            a, l = (n-1)//b+1, (s-1)//b+1
            products = u*(a*a+a*l+l*l)
            outputs = a*a+u*(a+l)
            work = g[s]+products*f[b]+w*((products-outputs)*b*b+n*n)
            if work < best[0]:
                best = work, s, b
                budget = work-g[s]
    return best


def packed_example(model, table, real, n):
    """Use the earlier 12/14-row schedules with the moved circuit on both sides.

    This is an upper bound for a whole order, without the optional rim on
    the candidate side. The alternative G_moved still gets every rim choice.
    """
    w, f = table.width, table.value
    bases = menu("moved")
    x, y, h = (n+2)//3, (n+1)//2, (n+5)//6
    best = None
    for t in range(4,14):
        for p in (12,14):
            r, a, b, c = projected(p,t)
            def group(v, prices):
                k = (v-1)//t**3+1
                return r*prices.value[k]+prices.width*(a+b+c)*k*k

            i, j = (x-1)//t**3+1, (y-1)//t**3+1
            z = w*(2*w*j-1)*i*i
            if model == "complex":
                z = min(z, 3*(2*j-1)*i*i+2*i*j+3*i*i)
            rect = (r*z+w*((a+b)*i*j+c*i*i+34*x*y+21*x*x)
                    +(15-p)*(f[x]+4*f[h]+w*x*x))
            row = rect, "rect", p, t
            best = row if best is None else min(best, row)
            if model == "complex":
                pair = (group(y,real)+(14-p)*real.value[y]+30*y*y+
                        real.value[n]+5*n*n)
                best = min(best, (pair,"pair",p,t))
            for d, count, linear in bases:
                if not 3 <= d <= 8:
                    continue
                v = (n-1)//d+1
                full, left = divmod(count,p)
                work = group(v,table)
                square = w*linear*v*v+full*work+min(work,left*f[v])
                best = min(best, (square,f"square-{d}",p,t))
    return best


def compare(model, tables, real, n):
    rows = [rim_minimum(t, n) for t in tables.values()]
    for t, (work, s, b) in zip(tables.values(), rows):
        if not (7*n <= 8*s <= 8*n and work <= t.value[n] and (b == 0) == (s == n)):
            raise ArithmeticError("invalid split")
    original, shared, moved = [z[0] for z in rows]
    if not moved <= shared <= original:
        raise ArithmeticError("incorrect ordering of circuit families")
    if 7*n >= 8*START[model]:
        for which, ref in (("original",original), ("shared",shared)):
            if 19*SCALE*(ref-moved) < 10*TARGETS[which]*ref:
                raise ArithmeticError("example contradicts the retained bound")
    grid, kind, p, t = packed_example(model, tables["moved"], real["moved"], n)
    print(f"{model} n={n} original={original} shared={shared} moved={moved} "
          f"total={1-moved/original:.6%} isolated={1-moved/shared:.6%} "
          f"grid={grid} {kind}/{p}/{t} plans="+",".join(f"{t.prefix(s)}/{s}/{b}" for t,(_,s,b) in zip(tables.values(),rows)))


def verify(orders):
    if any(n < 1 or n > 20000 for n in orders):
        raise ValueError("point reports support orders 1 through 20000")
    for p, s, t in zip(*(menu(k) for k in ("original", "shared", "moved")), strict=True):
        if not (p[:2] == s[:2] == t[:2] and p[2] >= s[2] >= t[2]):
            raise ArithmeticError("unordered base charges")
    if menu("shared", True) != menu("moved", True):
        raise ArithmeticError("free-scale control should tie")
    limit = max(64*(max(START.values())-1), *orders, 1025)
    real = {}
    for model in START:
        tables = {name:build(name, model, limit, real.get(name) if model == "complex" else None)
                  for name in ("original", "shared", "moved")}
        if model == "real":
            real = tables
        verify_model(model, tables)
        for n in orders:
            compare(model, tables, real, n)


if __name__ == "__main__":
    import sys
    verify(tuple(map(int, sys.argv[1:])))
