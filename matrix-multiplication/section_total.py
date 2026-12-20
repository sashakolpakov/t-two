"""Total real-arithmetic bounds against the reweighted recursive reference.

Source prices and support checks are independent of the endpoint search.
The stored certificate is verified from the circuit parameters, including
the common rim option and the costs of all extra LITA-32 layers.
"""
from functools import cache
from pathlib import Path
import json

from batch_linear import batch_cost
from section_arithmetic import cost
from weighted_cover import build, menu, rim_minimum

LIMIT = 65536
DEN = 10000
SCALE = 10**6
BASES = {d: (r, a) for d, r, a in menu("moved")}
BATCHES = (12, 14, 23, 24)
FLOORS = {"real": 467, "complex": 683}  # hundredths, per scalar component
# Finite bands are half open and use basis points. Infinite continuation
# uses closed real intervals and the last full factor-32 window.
FINITE = ((25250, 26000, 50), (26000, 30000, 100), (30000, 40000, 150),
          (40000, 50000, 200), (50000, LIMIT, 300))
TAIL = ((LIMIT, 131072, 400), (131072, 32*131072, 1000))
SOLO_START = {"real": 51200, "complex": 40000}
SOLO_TAIL = ((LIMIT, 32*LIMIT, 150),)
PATH = Path(__file__).with_name("section-total.json")


def ceil(n, d):
    return (n+d-1)//d


def check_floor(table, name):
    """F(n) >= w*(lambda*n^omega - 8.5*n^2), before the optional rim."""
    f, w, lam = table.value, table.width, FLOORS[name]
    if not (32**913 < 14180**331 and 14180**120 < 32**331 and
            BASES[32] == (14180, 113303) and 113303 <= 9*(14180-32**2)):
        raise ArithmeticError("incompatible scale or exponent")
    for n in range(1, LIMIT+1):
        if (50*(2*f[n]+17*w*n*n))**120 < (w*lam)**120*n**331:
            raise ArithmeticError(f"reference floor failed at {n}")
        if n < 16 and f[n] < w*n**3:
            raise ArithmeticError("small-tile density")
    for d, (r, a) in BASES.items():
        if d == 32:
            if 2*a < 17*(r-d*d):
                raise ArithmeticError("missing map cost")
            continue
        # m >= 1024 and m^(omega-2) > 128 in the induction step.
        lhs = 256*lam*r-100*max(0, 17*(r-d*d)-2*a)
        if lhs <= 0 or lhs**120 < (256*lam)**120*d**331:
            raise ArithmeticError(f"base deficit at {d}")
    if not (3**331 < 21**120 and 6**331 < 141**120 and
            150*(141+4*21) > 11*21*141 and
            3*FLOORS["real"]-2*FLOORS["complex"] >= 30):
        raise ArithmeticError("rectangular or conversion step")
    if not (lam*6*8 > 850*25 and lam**5 < LIMIT*100**5):
        raise ArithmeticError("tile density lemma")


@cache
def batch_counts(method, t):
    if method == "centered":
        counts = batch_cost(t)
        return 24, counts["products"], sum(counts.values())-counts["products"]
    rank, a, b, z = cost(method, t)
    return method, rank, a+b+z


class Schedules:
    def __init__(self, name, real):
        self.name = name
        self.real = real
        self.table = real if name == "real" else build("moved", "complex", LIMIT, real)
        self.w = self.table.width
        self.f = self.table.value

    def square(self, d, method, t, k, v=None):
        """Charge a full outer decomposition, including all padding."""
        r, maps = BASES[d]
        if v is None:
            v = k*t**3
        if not (0 < v <= k*t**3):
            raise ValueError("batch too small")
        p, rank, linear = batch_counts(method, t)
        one = rank*self.f[k]+self.w*linear*k*k
        groups, left = divmod(r, p)
        last = one if left else 0
        if groups and v <= LIMIT:
            last = min(last, left*self.f[v])
        return groups*one+last+self.w*maps*v*v

    def pair_maps(self, n):
        return 5*n*n

    def point(self, i, j):
        w = self.w
        price = w*(2*w*j-1)*i*i
        if self.name == "complex":
            price = min(price, 3*(2*j-1)*i*i+2*i*j+3*i*i)
        return price

    def charge(self, n, plan):
        """Reconstruct an explicit circuit for a given square side."""
        kind, d, p, t, k = plan
        if (p not in BATCHES or t < 2 or k < 1 or k > LIMIT or
                any(type(x) != int for x in (d, p, t, k))):
            raise ArithmeticError("invalid batch")
        if kind == "square" and d in BASES and n == d*k*t**3:
            return self.square(d, p, t, k)
        if p > 14 or n > LIMIT:
            raise ArithmeticError("unsupported plan")
        rank, a, b, z = cost(p, t)
        if kind == "pair" and self.name == "complex" and d == 2 and k == ceil(n, 2*t**3):
            h, real = ceil(n, 2), self.real.value
            return (rank*real[k]+(a+b+z)*k*k+(14-p)*real[h]+30*h*h
                    +real[n]+self.pair_maps(n))
        if kind != "rect" or d != 3 or k != ceil(n, 3*t**3):
            raise ArithmeticError("invalid core dimensions")
        x, y, h = ceil(n, 3), ceil(n, 2), ceil(n, 6)
        j = ceil(y, t**3)
        w = self.w
        return (rank*self.point(k, j)+w*((a+b)*k*j+z*k*k+34*x*y+21*x*x)
                +(15-p)*(self.f[x]+4*self.f[h]+w*x*x))

    def frontier(self, large=False, batches=BATCHES):
        # Keep at most one witness in each narrow geometric bucket in the
        # large search. This is optional and only bounds generation memory.
        top = TAIL[-1][1] if large else LIMIT
        records = {}

        def offer(n, work, plan):
            width = max(1, n >> 12) if large else 1
            key = width, n//width
            if key not in records or work < records[key][1]:
                records[key] = n, work, plan

        for p in batches:
            for t in range(5, 25):
                q = t**3
                for d, (r, _) in BASES.items():
                    if r+1 < p:
                        continue
                    for k in range(1, min(49 if large else 97, top//(d*q)+2)):
                        n = d*q*k
                        if large and n < LIMIT:
                            continue
                        offer(n, self.square(d, p, t, k), ("square", d, p, t, k))
                if large or p > 14:
                    continue
                if self.name == "complex":
                    for k in range(1, LIMIT//(2*q)+1):
                        n = 2*q*k
                        plan = "pair", 2, p, t, k
                        offer(n, self.charge(n, plan), plan)
                for m in (2, 3):
                    for n in range(m*q, LIMIT+1, m*q):
                        plan = "rect", 3, p, t, ceil(n, 3*q)
                        offer(n, self.charge(n, plan), plan)
        out = []
        for row in sorted(records.values(), reverse=True):
            if not out or row[1] < out[-1][1]:
                out.append(row)
        return out[::-1]

    @cache
    def tile_density(self):
        # Fixed-point lower bound on work per unit long-side area for
        # thickness h. Suffix minimization makes it nondecreasing.
        area = [0]*(LIMIT+1)
        unit = SCALE*self.f[1]
        for b in range(1, LIMIT+1):
            unit = min(unit, SCALE*self.f[b]//b**3)
            area[b] = unit*b
        unit = SCALE*self.f[LIMIT]
        for b in range(LIMIT, 0, -1):
            unit = min(unit, SCALE*self.f[b]//(b*b))
            area[b] = min(area[b], unit)
            if b < LIMIT:
                area[b] = min(area[b], area[b+1])
        return area

    @cache
    def lower(self, n):
        area = self.tile_density()
        return min(SCALE*self.f[n-h]+(n*n+n*(n-h)+(n-h)**2)*area[h]
                   for h in range(n//8+1))//SCALE

    def rim(self, n, s, b, upper=True):
        if not 1 <= b <= n or not 7*n <= 8*s < 8*n:
            raise ArithmeticError("invalid remainder")
        x, y, u = ceil(n, b), ceil(s, b), ceil(n-s, b)
        count = u*(x*x+x*y+y*y)
        additions = count*b*b
        if not upper:
            additions += n*n-(x*x+u*(x+y))*b*b
        return count*self.f[b]+self.w*additions

    def extend(self, start, budget, entries):
        """Try padding first. A tiled rim is needed only between endpoints."""
        best = (start-1,)
        for s, c, plan in entries:
            if c > budget:
                break
            if s >= start:
                best = (s, s, 0, plan)
        if best[0] >= start:
            return best
        for s, c, plan in reversed(entries):
            if 8*s < 7*max(start, best[0]+1):
                break
            if s >= start or c > budget:
                continue
            for b in range(1, 2049):
                a, z = max(start, best[0]+1), 8*s//7+1
                if a >= z:
                    break
                if c+self.rim(a, s, b) > budget:
                    continue
                while a+1 < z:
                    m = (a+z)//2
                    if c+self.rim(m, s, b) <= budget:
                        a = m
                    else:
                        z = m
                best = (a, s, b, plan)
        if best[0] < start:
            raise ArithmeticError(f"no certificate at {start} for {self.name}")
        return best

    def sample(self, n):
        """Compare the same endpoints and all common residual tile sizes."""
        if not 1 <= n <= LIMIT:
            raise ValueError("sample outside price table")
        ref, s, b = rim_minimum(self.table, n)
        previous = {n: (ref, ("reference", s, b))}
        weighted = {}
        for t in range(4, 25):
            q = t**3
            for p in (12, 14, "centered", 23, 24):
                options = weighted if p in (23, 24) else previous

                def offer(side, price, key):
                    if side not in options or price < options[side][0]:
                        options[side] = (price, key)

                def sides(*steps):
                    return {n, *(n//step*step for step in steps
                                 if 8*(n//step*step) >= 7*n)}

                if p in (12, 14):
                    for side in sides(2*q, 3*q):
                        plan = "rect", 3, p, t, ceil(side, 3*q)
                        offer(side, self.charge(side, plan), plan)
                        if self.name == "complex":
                            plan = "pair", 2, p, t, ceil(side, 2*q)
                            offer(side, self.charge(side, plan), plan)
                for d, (r, _) in BASES.items():
                    if r+1 < batch_counts(p, t)[0]:
                        continue
                    for side in sides(d*q):
                        k = ceil(side, d*q)
                        value = self.square(d, p, t, k, ceil(side, d))
                        offer(side, value, ("square", d, p, t, k))

        @cache
        def cheapest(side):
            if side == n:
                return 0, 0
            return min((self.rim(n, side, b, False), b) for b in range(1, n+1))

        def finish(options):
            value, plan = options[n]
            result = value, n, 0, plan
            for side, (base, plan) in options.items():
                area = (n*n+n*side+side*side)*self.tile_density()[n-side]
                if SCALE*base+area >= SCALE*result[0]:
                    continue
                extra, b = cheapest(side)
                if base+extra < result[0]:
                    result = base+extra, side, b, plan
            return result
        old = finish(previous)
        new = finish(weighted)
        return ref, old, new

    def tail_ok(self, a, side, charge, bp):
        # Reserve nine operations per component and area for all outer layers.
        lhs = DEN*100*(charge+9*self.w*side*side)
        rhs = (DEN-bp)*self.w*FLOORS[self.name]
        return lhs**331 <= rhs**331*a**913

    def witness(self, table, n):
        """Apply a verified interval at any integer n in its range."""
        if n < table[0][0]:
            raise ValueError("order below certificate")
        scale = 1
        while n > table[-1][1]*scale:
            scale *= 32
        a, e, s, b, plan = next(row for row in reversed(table) if row[0]*scale <= n <= row[1]*scale)
        c = self.charge(s, plan)
        if b:
            if scale != 1:
                raise ArithmeticError("tiled core in the infinite tail")
            c += self.rim(n, s, b, False)
        side = s
        while side < s*scale:
            c = 14180*c+113303*self.w*side*side
            side *= 32
        return c, scale, s, b, plan

    def bands(self, solo):
        if solo:
            return ((SOLO_START[self.name], LIMIT, 150),), SOLO_TAIL
        return FINITE, TAIL

    def generate(self, solo=False):
        finite, tail = self.bands(solo)
        batches = (24,) if solo else BATCHES
        small = self.frontier(False, batches)
        large = self.frontier(True, batches)
        table = []
        for lo, hi, bp in finite:
            a = lo
            while a < hi:
                end, s, b, plan = self.extend(a, self.lower(a)*(DEN-bp)//DEN, small)
                end = min(end, hi-1)
                table.append((a, end, s, b, plan))
                a = end+1
        for lo, hi, bp in tail:
            a = lo
            while a < hi:
                left, right = -1, len(large)
                while left+1 < right:
                    m = (left+right)//2
                    if self.tail_ok(a, *large[m][:2], bp):
                        left = m
                    else:
                        right = m
                if left < 0 or large[left][0] <= a:
                    raise ArithmeticError(f"large gap at {a} for {self.name}")
                s, _, plan = large[left]
                end = min(hi, s)
                table.append((a, end, s, 0, plan))
                a = end
        return table

    def verify(self, table, solo=False):
        finite, tail = self.bands(solo)
        ranges = finite+tail
        if (tail[-1][1] != 32*tail[-1][0] or tail[0][0] != LIMIT or
                any(b != c or i > j for (_, b, i), (c, _, j) in zip(ranges, ranges[1:]))):
            raise ArithmeticError("band geometry")
        cursor = 0
        for lo, hi, bp in ranges:
            at = lo
            first = cursor
            while at < hi:
                a, e, s, b, plan = table[cursor]
                if any(type(x) != int for x in (a, e, s, b)) or a != at or b < 0:
                    raise ArithmeticError("broken interval")
                if solo and (plan[0] != "square" or plan[2] != 24):
                    raise ArithmeticError("the control requires 24-row batches")
                charge = self.charge(s, plan)
                if lo < LIMIT:
                    if not a <= e < hi:
                        raise ArithmeticError("finite interval geometry")
                    if b:
                        if not s < a or b > a:
                            raise ArithmeticError("ineligible tile")
                        charge += self.rim(e, s, b)
                    elif e > s:
                        raise ArithmeticError("unpadded endpoint")
                    if DEN*charge > (DEN-bp)*self.lower(a):
                        raise ArithmeticError(f"underfunded at {a}")
                    at = e+1
                else:
                    if b or not a < e <= min(hi, s) or not self.tail_ok(a, s, charge, bp):
                        raise ArithmeticError(f"tail mismatch at {a}")
                    at = e
                cursor += 1
            print(self.name, "only24" if solo else "all", lo, hi, bp, "bp",
                  cursor-first, "intervals")
        if cursor != len(table):
            raise ArithmeticError("extra intervals")


# t minimum, percentage off each of the two full-batch rates,
# first uniform real k, first uniform complex k.
CROSS = ((10, 1, 16, 10), (12, 1, 7, 4), (12, 5, 12, 8),
         (14, 5, 7, 4), (14, 10, 14, 9), (16, 10, 9, 5),
         (18, 10, 7, 4), (20, 15, 9, 6), (24, 15, 7, 4))


def positive_polynomial(values):
    """Nonnegative Newton coefficients at ten consecutive integers."""
    if len(values) != 10:
        raise ArithmeticError("expected degree at most nine")
    while values:
        if values[0] < 0:
            raise ArithmeticError("negative forward difference")
        values = [y-x for x, y in zip(values, values[1:])]


def crossover(model):
    f, w = model.f, model.w
    for start, pct, kr, kc in CROSS:
        k = kr if w == 1 else kc
        # For every k' >= k, F(k')/(w k'^2) >= F(k)/(w k^2).
        # Use the proved analytic floor beyond LIMIT.
        if (any(f[j]*k*k < f[k]*j*j for j in range(k, LIMIT+1)) or
                100*f[k] > w*k*k*(FLOORS[model.name]*4096-850)):
            raise ArithmeticError("point workload bound")

        def terms(t, p):
            _, r, a = batch_counts(p, t)
            _, h, b = batch_counts(24, t)
            return 24*(100-pct)*r-p*100*h, 24*(100-pct)*a-p*100*b

        def gap(t, p, j):
            x, y = terms(t, p)
            return x*f[j]+y*w*j*j

        # The coefficient of F and the whole difference at k each
        # have degree at most nine on each parity of the digit size.
        for p in (12, 14):
            for first in (start, start+1):
                positive_polynomial([terms(first+2*i, p)[0] for i in range(10)])
                positive_polynomial([gap(first+2*i, p, k) for i in range(10)])
        if not any(gap(t, p, k-1) < 0 for p in (12, 14) for t in (start, start+1)):
            raise ArithmeticError("missing failure just below crossover")
    print(model.name, len(CROSS), "sharp batch thresholds verified")


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate", action="store_true")
    parser.add_argument("orders", nargs="*", type=int)
    parser.add_argument("--plan", type=int, action="append", default=[],
                        help="print a verified construction for any order from 25250")
    args = parser.parse_args()
    tables = {} if args.regenerate else json.loads(PATH.read_text())
    real = build("moved", "real", LIMIT)
    for name in FLOORS:
        model = Schedules(name, real)
        check_floor(model.table, name)
        for solo in (False, True):
            key = name+("-only24" if solo else "")
            if args.regenerate:
                tables[key] = model.generate(solo)
            model.verify(tables[key], solo)
            for n in args.plan:
                if not solo or n >= SOLO_START[name]:
                    print("witness", key, n, model.witness(tables[key], n))
        crossover(model)
        for n in args.orders:
            ref, old, new = model.sample(n)
            best = min(old[0], new[0])
            print(name, n, ref, old, new, f"total {1-best/ref:.3%}",
                  f"increment {1-best/old[0]:.3%}")
    if args.regenerate:
        PATH.write_text("{\n"+",\n".join(
            '  "'+name+'": [\n'+",\n".join("    "+json.dumps(r) for r in rows)+"\n  ]"
            for name, rows in tables.items())+"\n}\n")


if __name__ == "__main__":
    main()
