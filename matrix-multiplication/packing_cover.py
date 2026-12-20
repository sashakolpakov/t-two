"""Verify retained arithmetic savings for packed square and rectangular products."""
from functools import cache

import arithmetic_cover as square
from packed_products import verify_hk, verify_winograd
from projected_grid import cost, prove
from rim_cover import (LIMIT, ceil_div, cover_one, exact_reference, floor_at,
                       lower_table, rim, upper_reference)


class Packed(square.Model):
    """Both sides have the same additional Hopcroft–Kerr option at every depth."""

    @property
    def real_model(self):
        return REAL

    @cache
    def rectangle(self, n, free=False):
        x, y = ceil_div(n, 3), ceil_div(n, 2)
        h = ceil_div(x, 2)
        extra = self.width*(34*x*y+21*x*x)
        single = self.reference(x, free)[0]+4*self.reference(h, free)[0]+self.width*x*x
        return x, y, extra, single

    @cache
    def reference(self, n, free=False):
        best = super().reference(n, free)
        if n > 1:
            x, y, extra, single = self.rectangle(n, free)
            if extra+15*single < best[0]:
                best = extra+15*single, ("HK", x, y)
        return best

    @cache
    def check_floor(self):
        super().check_floor()
        # 15*(3^-omega + 4*6^-omega) >= 15*(1/21+4/141) > 11/10.
        if not (3**331 < 21**120 and 6**331 < 141**120 and
                150*(141+4*21) > 11*21*141 and self.numerator >= 4*self.denominator):
            raise ArithmeticError("invalid rectangular induction")

    def charge(self, n, kind, p, t, d):
        """A single feasible schedule. Sizes of the unbatched terms are unpadded."""
        w = self.width
        if kind == "prior":
            size, work, *_ = self.schedule(d, p, t, ceil_div(n, d*t**3))
            if size != n:
                raise ArithmeticError("invalid prior endpoint")
            return work
        r, a, b, c = cost(p, t)

        def group(model, h):
            k = ceil_div(h, t**3)
            return r*model.reference(k)[0] + model.width*(a+b+c)*k*k

        if kind == "pair" and self.allow_3m and d == 2:
            h = ceil_div(n, 2)
            return (group(REAL, h) + (14-p)*REAL.reference(h)[0] + 30*h*h +
                    REAL.reference(n)[0] + 5*n*n)
        if kind == "square":
            h = ceil_div(n, d)
            count, g, z = square.BASES[d]
            num, rest = divmod(count, p)
            if num == 0:
                raise ValueError("too few outer terms")
            one = group(self, h)
            return w*(g+z)*h*h + num*one + min(one, rest*self.reference(h)[0])
        if kind == "rect" and d == 3:
            x, y, extra, single = self.rectangle(n)
            i, j = ceil_div(x, t**3), ceil_div(y, t**3)
            point = w*(2*w*j-1)*i*i
            if self.allow_3m:
                point = min(point, 3*(2*j-1)*i*i+2*i*j+3*i*i)
            return r*point + w*((a+b)*i*j+c*i*i) + extra + (15-p)*single
        raise ValueError("unknown plan")

    def independent(self, n, kind, d):
        """Cost of this outer choice with all products evaluated separately."""
        if kind == "pair" and self.allow_3m:
            h = ceil_div(n, 2)
            return 14*REAL.reference(h)[0]+30*h*h+5*n*n+REAL.reference(n)[0]
        if kind == "rect":
            _, _, extra, single = self.rectangle(n)
            return extra+15*single
        if kind == "square":
            h = ceil_div(n, d)
            r, a, s = square.BASES[d]
            return r*self.reference(h)[0]+self.width*(a+s)*h*h
        raise ValueError("no independent control")

    def menu(self):
        for t in range(4, 14):
            for p in (12, 14):
                if self.allow_3m:
                    yield "pair", p, t, 2
                yield "rect", p, t, 3
                for d in (3, 4, 5, 6, 7, 8):
                    yield "square", p, t, d

    def best(self, n):
        return min((self.charge(n, *plan), plan) for plan in self.menu())

    @cache
    def frontier(self):
        candidates = {}
        for plan in self.menu():
            kind, p, t, d = plan
            for side in ((d,) if kind != "rect" else (2, 3)):
                step = side*t**3
                for n in range(step, LIMIT+step, step):
                    row = self.charge(n, *plan), plan
                    if n not in candidates or row < candidates[n]:
                        candidates[n] = row
        for n, work, d, p, t, k in self.anchors():
            if n > 2*LIMIT:
                break
            if n not in candidates or work < candidates[n][0]:
                candidates[n] = work, ("prior", p, t, d)
        kept = []
        for n, (work, plan) in sorted(candidates.items(), reverse=True):
            if not kept or work < kept[-1][1]:
                kept.append((n, work, plan))
        return tuple(reversed(kept))


REAL, FLEX, DIRECT = (Packed(**vars(m)) for m in (square.REAL, square.FLEX, square.COMPLEX))


@cache
def intervals(model, start, basis_points=50):
    """Certify one consecutive range. Every witness is repriced from its parameters."""
    prices, charges = lower_table(model)
    cores = {n: plan for n, work, plan in model.frontier()}
    results = []
    lo = start
    while lo < LIMIT:
        lower = floor_at(lo, prices, charges)
        budget = lower*(10000-basis_points)//10000
        end, side, tile, work = cover_one(model, lo, budget, model.frontier())
        if end < lo:
            # The last singles or the third real product can be cheaper
            # at the actual order than at the next convenient multiple.
            work, plan = model.best(lo)
            if work > budget:
                raise ArithmeticError(f"gap at {lo}, minimum tried {work}, budget {budget}")
            left, right = lo, LIMIT-1
            while left < right:
                mid = (left+right+1)//2
                if model.charge(mid, *plan) <= budget:
                    left = mid
                else:
                    right = mid-1
            end = side = left
            tile = 0
            work = model.charge(side, *plan)
        else:
            plan = cores[side]
        if not (lo <= end and (tile == 0 and end == side or
                               1 <= tile <= lo and side < lo and 7*end <= 8*side)):
            raise ArithmeticError("invalid interval geometry")
        checked = model.charge(side, *plan)
        if tile:
            checked += rim(model, end, side, tile, True)
        if checked != work or checked > budget:
            raise ArithmeticError("interval price mismatch")
        results.append((lo, min(end,LIMIT-1), side, tile, work, lower, plan))
        lo = end+1
    return tuple(results)


def comparison(model, n, proof):
    ref = exact_reference(model, n)
    price, scheme = model.best(n)
    candidate = price, n, 0, scheme
    for lo, hi, s, b, cost_upper, lower, plan in proof:
        if lo <= n <= hi:
            work = model.charge(s, *plan)
            if b:
                work += rim(model, n, s, b)
            if work > cost_upper or ref[0] < lower:
                raise ArithmeticError("violated interval estimate")
            candidate = min(candidate, (work, s, b, plan))
    return ref, candidate


CASES = (("complex with 3M", FLEX, 6629),
         ("real", REAL, 9807),
         ("direct complex", DIRECT, 7500))


def verify(model, start, verbose):
    # Inherited checks use the stronger reference by dynamic dispatch.
    model.check_floor()
    model.finite()
    model.infinite()
    windows = upper_reference(model)
    rows = intervals(model, start)
    print(f"{start}..{LIMIT-1} with optional rim, {len(rows)} intervals, "
          f"{windows} reference upper-bound intervals")
    if verbose:
        print("first last side tile cost-upper reference-lower plan p t d")
        for lo, hi, side, tile, work, lower, plan in rows:
            print(lo, hi, side, tile, work, lower, *plan)
    return rows


def show(model, n, proof, controls=False):
    (ref, core, b), (work, side, tile, plan) = comparison(model, n, proof)
    kind, p, t, d = plan
    print(f"n={n} reference={ref} core={core} tile={b} "
          f"candidate={work} side={side} tile={tile} {kind} p={p} t={t} d={d} "
          f"saving={1-work/ref:.6%}")
    if controls and kind != "prior":
        rest = rim(model, n, side, tile) if tile else 0
        independent = model.independent(side, kind, d)+rest
        v12, v14 = (model.charge(side, kind, size, t, d)+rest for size in (12, 14))
        if ref > independent or work != (v12 if p == 12 else v14):
            raise ArithmeticError("control prices inconsistent")
        print(f"  same outer and digit length, independent={independent} p12={v12} p14={v14}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-intervals", action="store_true")
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("orders", type=int, nargs="*")
    args = parser.parse_args()
    if any(not 1 <= n <= LIMIT for n in args.orders):
        parser.error(f"examples require 1 <= n <= {LIMIT}")
    verify_hk()
    verify_winograd()
    for size in (12, 14):
        prove(size)
    for name, model, start in CASES:
        print(name)
        rows = verify(model, start, args.print_intervals)
        for order in args.orders:
            show(model, order, rows, args.controls)
