"""Exact, low-memory sampled prices with all five grids and both packings.

Each mode minimizes over all digit lengths t>=4 and all rim choices.
The outer tables keep a single charge per order. Reconstruct selected
plans by enumerating a single side, independently of the endpoint sweep.
"""
from array import array
from functools import cache
from itertools import chain

from broad_cover import METHODS, rectangle_prices, progression
from eisenstein import exterior
from section_arithmetic import cost
from section_total import batch_counts, ceil
from transported import options, prices, MAX
from weighted_cover import rim_minimum

ORDERS = (256, 512, 1024, 2048, 3072, 4096, 4608, 6144, 8192, 12288,
          16384, 32768, 65536)
DIGITS = range(4, 43)
INF = (1 << 64)-1


def tail(counts=batch_counts):
    # From t=41 on every point side equals one, even at the largest order.
    if 41**3 < MAX:
        raise ArithmeticError("need a larger digit range")
    for method in METHODS:
        for part in (1, 2):
            def difference(t):
                return counts(method, t+2)[part]-counts(method, t)[part]
            for t in (41, 42):
                progression(t, 2, difference)


@cache
def bank(method, counts=batch_counts):
    return tuple((t, t**3, *counts(method, t)[1:]) for t in DIGITS)


def batch(v, method, f, w, counts=batch_counts):
    """One full grid for products of side v."""
    return min((r*f[k]+w*a*k*k, t, k) for t, q, r, a in bank(method, counts)
               for k in ((v-1)//q+1,))


def endpoints(n, method, f, w, counts=batch_counts):
    # For t fixed the price is constant on (q(k-1),qk]. Its suffix
    # minimum over the last covered positions gives the exact envelope.
    z = array("Q", [INF])*(n+1)
    for _, q, r, a in bank(method, counts):
        for k in range(1, ceil(n,q)+1):
            side = min(k*q,n)
            z[side] = min(z[side], r*f[k]+w*a*k*k)
    for v in range(n-1, 0, -1):
        z[v] = min(z[v], z[v+1])
    return z


def grouped(rank, p, charge, one):
    groups, left = divmod(rank, p)
    return groups*charge+min(left*one, charge)


class Cores:
    def __init__(self, table, real, bases, encoded=False, *, maps=None):
        self.table = table
        self.f = table.value
        self.w = table.width
        self.n = len(self.f)-1
        self.real = real.value
        self.bases = bases
        self.encoded = encoded
        self.counts, self.grid_cost = maps or (batch_counts, cost)

    def rectangular_point(self, i, j):
        return rectangle_prices(i, j)[self.w-1+int(self.encoded)]

    def rectangle(self, p, t, i, j):
        r, a, b, z = self.grid_cost(p, t)
        return r*self.rectangular_point(i,j)+self.w*((a+b)*i*j+z*i*i)

    def outside(self, n, p):
        x, y, h = ceil(n,3), ceil(n,2), ceil(n,6)
        leftover = self.f[x]+4*self.f[h]+self.w*x*x
        return self.w*(34*x*y+21*x*x)+(15-p)*leftover

    def pair(self, n, p):
        u = ceil(n,2)
        return (14-p)*self.real[u]+30*u*u+self.real[n]+(4 if self.encoded else 5)*n*n

    def sweep(self):
        n, f, w = self.n, self.f, self.w
        z = f[:]
        for method in METHODS:
            p = self.counts(method, 4)[0]
            grid = endpoints(ceil(n,3), method, f, w, self.counts)
            for d, rank, a, _, _ in self.bases:
                if rank+1 < p:
                    continue
                if d < 3:
                    raise ArithmeticError("unexpected small outer base")
                for v in range(1, ceil(n,d)+1):
                    if grid[v] >= p*f[v]:
                        continue
                    price = w*a*v*v+grouped(rank, p, grid[v], f[v])
                    i = min(n, d*v)
                    if price < z[i]:
                        z[i] = price

        for p in (12, 14):
            # For each t, at least one of the two point dimensions changes
            # just after every endpoint, apart from the upper truncation.
            rect = array("Q", [INF])*(n+1)
            for t in DIGITS:
                q = t**3
                for s in chain(range(2*q,n,2*q), range(3*q,n,3*q), (n,)):
                    rect[s] = min(rect[s], self.rectangle(p,t,ceil(s,3*q),ceil(s,2*q)))
            if w == 2:
                pair = endpoints(ceil(n,2), p, self.real, 1, self.counts)
            best = INF
            for s in range(n, 0, -1):
                best = min(best, rect[s])
                z[s] = min(z[s], best+self.outside(s,p))
                if w == 2:
                    z[s] = min(z[s], pair[ceil(s,2)]+self.pair(s,p))
        for i in range(n-1, 0, -1):
            z[i] = min(z[i], z[i+1])
        return z

    def plans(self, n):
        """Recompute all choices at n directly, including intermediate t's."""
        yield self.f[n], ("unbatched",)
        for method in METHODS:
            p = self.counts(method, 4)[0]
            for d, rank, a, base, levels in self.bases:
                if rank+1 >= p:
                    v = ceil(n, d)
                    charge, t, k = batch(v, method, self.f, self.w, self.counts)
                    work = grouped(rank, p, charge, self.f[v])+self.w*a*v*v
                    yield work, ("square", base, levels, str(method), t, k)
        for p in (12, 14):
            if self.w == 2:
                charge, t, k = batch(ceil(n,2), p, self.real, 1, self.counts)
                yield charge+self.pair(n,p), ("pair", p, t, k)
            for t in DIGITS:
                q = t**3
                i, j = ceil(n, 3*q), ceil(n, 2*q)
                yield self.rectangle(p,t,i,j)+self.outside(n,p), ("rect", p, t, i, j)


def envelope(n, depth, shift, field, *, four=None, maps=None):
    real = prices(n, shift, depth, four=four)
    bases = options(shift, depth, four=four)
    f = real if field == "real" else prices(n, shift, depth, real, four=four)
    plan = Cores(f, real, bases, maps=maps)
    cores = plan.sweep()
    inner = None
    if field == "converted":
        e = prices(n, shift, depth, real, encoded=True, four=four)
        inner = Cores(e, real, bases, encoded=True, maps=maps)
        change = inner.sweep()
        f = exterior(f, e)
        for s in range(1, n+1):
            cores[s] = min(cores[s], change[s]+9*s*s)
    return f, cores, plan, inner


def compare(orders, depth, shift, field, *, four=None, maps=None):
    f, cores, plan, inner = envelope(max(orders), depth, shift, field, four=four, maps=maps)
    result = {}
    for size in orders:
        value, s, b = rim_minimum(f, size, cores)
        best = min(plan.plans(s))
        if inner:
            alt, route = min(inner.plans(s))
            if alt+9*s*s < best[0]:
                best = alt+9*s*s, ("E", *route)
        if best[0] != cores[s]:
            raise ArithmeticError(f"endpoint mismatch at {s}")
        result[size] = value, s, b, best[1]
    return result


def main(orders):
    if not all(1 <= n <= MAX for n in orders):
        raise ValueError("orders must be in 1..65536")
    tail()
    for field in ("real", "complex"):
        rows = []
        specs = [(0,False,field), (4,False,field)]
        if field == "complex":
            specs.extend(((4,False,"converted"), (4,True,"converted")))
        else:
            specs.append((4,True,field))
        for depth, shift, mode in specs:
            result = compare(orders, depth, shift, mode)
            rows.append(result)
            for n in orders:
                print("plan", field, depth, shift, mode, n, *result[n])
        for n in orders:
            costs = [r[n][0] for r in rows]
            if costs != sorted(costs, reverse=True):
                raise ArithmeticError("lost option")
            print(field, n, *costs, *(f"{1-costs[-1]/v:.4%}" for v in costs[:-1]))


if __name__ == "__main__":
    import sys
    main(tuple(map(int, sys.argv[1:])) or ORDERS)
