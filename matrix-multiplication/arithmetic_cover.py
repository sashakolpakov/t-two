"""Prove a uniform operation saving over recursively optimized square schedules."""
from bisect import bisect_left
from functools import cache
from dataclasses import dataclass

import batch_linear
import check
import sparse_grid
from practical_bases import LILLE, LITA


def small_bases():
    # Winograd's seven-product variant, and the BILR cyclic formula.
    uses = (*check.CUBES, *(x for orbit in check.ORBITS.values() for x in orbit))
    sums = 3*sum(len(check.coordinate_form(x)) for x in uses)-2*23-9
    if sums != 92:
        raise ArithmeticError("unexpected size-three linear count")
    return {2: (7, 15, 0), 3: (23, sums, 0)}


BASES = {**small_bases(), **LILLE, **LITA}
# Lower endpoints, guaranteed savings in basis points and free-scale savings.
# None means that only the standard comparison is asserted.
COMPLEX_BANDS = ((10000, 10, None), (12288, 100, None), (20000, 200, None),
                 (26000, 400, 200), (32768, 700, 500), (65536, 800, 800))
REAL_BANDS = ((17000, 100, None), (30000, 400, 100), (40000, 500, 200),
              (60000, 800, 500), (131072, 1000, 1000))
FLEX_BANDS = ((17000, 200, None), (30000, 400, 200), (32768, 500, 200),
              (60000, 800, 500), (131072, 1000, 1000))


@cache
def batch(p, t):
    """Products and scalar linear operations. A complex sum costs two reals."""
    if p == 14:
        return sparse_grid.rank_bound(14, t), sparse_grid.linear(t)//2
    if p == 24:
        counts = batch_linear.batch_cost(t)
        r = counts["products"]
        return r, sum(counts.values())-r
    raise ValueError("no map count for this batch")


@dataclass(frozen=True)
class Model:
    width: int             # 1 for real entries and 2 for complex
    numerator: int         # normalized lower-bound coefficient
    denominator: int
    bands: tuple
    allow_3m: bool = False

    @property
    def start(self):
        return self.bands[-1][0]

    @property
    def last(self):
        return self.start*32

    @property
    def real_model(self):
        return REAL

    @cache
    def reference(self, n, free=False):
        """Minimum real operations and a sequence of bases. Last size is classical."""
        if n < 1:
            raise ValueError("nonpositive order")
        best = (self.width*(2*self.width*n-1)*n*n, (n,))
        if n == 1:
            return best
        if self.allow_3m:
            work, path = self.real_model.reference(n, free)
            if 3*work+5*n*n < best[0]:
                best = 3*work+5*n*n, ("3M",)+path
        for d, (r, a, s) in BASES.items():
            m = (n+d-1)//d
            work, path = self.reference(m, free)
            total = r*work + self.width*(a + (0 if free else s))*m*m
            if total < best[0]:
                best = total, (d,)+path
        return best

    def schedule(self, d, p, t, k):
        r, a, s = BASES[d]
        if min(t, k) < 1 or p > r:
            raise ValueError("invalid batch parameters")
        q = k*t**3
        products, maps = batch(p, t)
        group = products*self.reference(k)[0]+self.width*maps*k*k
        groups, rest = divmod(r, p)
        single = rest*self.reference(q)[0]
        if single > group:
            groups += 1
            rest = single = 0
        return d*q, groups*group+single+self.width*(a+s)*q*q, groups, rest

    @cache
    def anchors(self):
        # Two parameters can lead to the same endpoint. Keep only the lowest cost.
        chosen = {}
        for p in (14, 24):
            for t in range(6, 26):
                for d, (r, _, _) in BASES.items():
                    if r < p:
                        continue
                    for k in range(1, min(65, self.last//(d*t**3)+2)):
                        n, cost, _, _ = self.schedule(d, p, t, k)
                        row = (n, cost, d, p, t, k)
                        if n not in chosen or row < chosen[n]:
                            chosen[n] = row
        retained = []
        for n in sorted(chosen, reverse=True):
            if not retained or chosen[n][1] < retained[-1][1]:
                retained.append(chosen[n])
        return tuple(reversed(retained))

    def find(self, n):
        data = self.anchors()
        return data[bisect_left(data, (n,))]

    @cache
    def check_floor(self):
        """Reference with free scales >= width*(lambda*n^omega - 21*n^2/2)."""
        num, den = self.numerator, self.denominator
        if not (32**913 < 14180**331 and 14180**120 < 32**331):
            raise ArithmeticError("invalid rational bracket")
        if LITA[32] != (14180, 139234, 39890):
            raise ArithmeticError("different LITA base")
        if self.allow_3m:
            self.real_model.check_floor()
            # 3*lambda_real - 2*lambda_flex leaves enough to absorb 11*n^2/2.
            if (self.width, num, den, self.real_model.numerator, self.real_model.denominator) != (2, 7, 1, 19, 4):
                raise ArithmeticError("3M induction parameters changed")
        for n in range(1, 40001):
            lhs = den*(2*self.reference(n, True)[0]+21*self.width*n*n)
            if lhs**120 < (2*self.width*num)**120*n**331:
                raise ArithmeticError(f"failed floor at {n}")
        for d, (r, a, _) in BASES.items():
            deficit = 21*(r-d*d)-2*a
            if d == 32:
                if deficit > 0:
                    raise ArithmeticError("32-step deficit")
                continue
            # 2*lambda*125*(r-d^(331/120)) >= max(0,deficit).
            lhs = 250*num*r-den*max(0, deficit)
            if lhs < 0 or lhs**120 < (250*num)**120*d**331:
                raise ArithmeticError(f"insufficient slack at base {d}")
        r, a, s = LITA[32]
        if a+s > 14*(r-32**2):
            raise ArithmeticError("cannot pay for the extra LITA layers")

    def finite(self):
        for (lo, save, free_save), (end, _, _) in zip(self.bands, self.bands[1:]):
            start = lo
            worst = [0, 1, 0]
            count = 0
            while start < end:
                n, cost, d, p, t, k = self.find(start)
                if n < start or self.schedule(d, p, t, k)[:2] != (n, cost):
                    raise ArithmeticError("anchor mismatch")
                ref = self.reference(start)[0]
                if 10000*cost > (10000-save)*ref:
                    raise ArithmeticError(f"charge comparison failed at {start}: {cost}/{ref}")
                if free_save is not None and 10000*cost > (10000-free_save)*self.reference(start, True)[0]:
                    raise ArithmeticError(f"free comparison failed at {start}")
                if cost*worst[1] > ref*worst[0]:
                    worst = cost, ref, start
                count += 1
                start = n+1
            print(f"{lo}..{end-1}: {count} intervals, worst charged ratio "
                  f"{worst[0]}/{worst[1]} at {worst[2]}")

    def infinite(self):
        start = self.start
        count = 0
        ratio = (10000-self.bands[-1][1], 10000)
        for n, cost, d, p, t, k in self.anchors():
            if n <= start:
                continue
            if self.schedule(d, p, t, k)[:2] != (n, cost):
                raise ArithmeticError("anchor mismatch")
            # Bound the padded schedule plus room for all further outer layers.
            lhs = self.denominator*ratio[1]*(cost+14*self.width*n*n)
            rhs = self.width*self.numerator*ratio[0]
            if lhs**331 > rhs**331*start**913:
                raise ArithmeticError(f"real window failed at {start}..{n}")
            start = n
            count += 1
            if start >= self.last:
                print(f"[{self.start}, {self.last}]: {count} closed intervals, "
                      f"then 32-fold extension, {ratio[0]}/{ratio[1]} ceiling")
                return
        raise ArithmeticError("missing end of window")

    def report(self, n):
        if n < 1:
            raise ValueError("nonpositive order")
        scale, layers = 1, 0
        while n > self.last*scale:
            layers += 1
            scale *= 32
        b, cost, d, p, t, k = self.find((n+scale-1)//scale)
        _, _, groups, singles = self.schedule(d, p, t, k)
        r, a, s = LITA[32]
        for _ in range(layers):
            cost = r*cost+self.width*(a+s)*b*b
            b *= 32
        print(f"n={n}, padded to {b}, layers={layers}, d={d}, p={p}, t={t}, k={k}, "
              f"batches={groups}, singles={singles}, cost={cost}")
        print(f"  point scheme {self.reference(k)[1]}, "
              f"singleton scheme {self.reference(t**3*k)[1] if singles else ()}")
        for free in (False, True):
            ref, path = self.reference(n, free)
            print(f"  {'free' if free else 'charged'} {ref}, {path}, saving {1-cost/ref:.5%}")


COMPLEX = Model(2, 81, 10, COMPLEX_BANDS)
REAL = Model(1, 19, 4, REAL_BANDS)
FLEX = Model(2, 7, 1, FLEX_BANDS, allow_3m=True)


if __name__ == "__main__":
    import sys

    for p in (13, 14):
        sparse_grid.certificate(p)
    for model, name in ((COMPLEX, "Direct complex"), (REAL, "Real"), (FLEX, "Complex with 3M")):
        print(name)
        model.check_floor()
        model.finite()
        model.infinite()
        for n in map(int, sys.argv[1:] or (4096, 6144, 8192, 10000, 12288, 16384, 32768, 65536)):
            model.report(n)
