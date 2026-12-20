"""Construct and verify an all-orders product count with weighted sections.

The verifier reads only the short witnesses and recomputes each charge.
Search choices affect the certificates found, not the verification rule.
"""
from functools import cache
from math import isqrt, prod
from pathlib import Path
import json

import asymmetric
import batch_compare
import centered
import shortened
from order_cover import BASES, blocks, ceil_div, within
from six_bound import hk
from weighted_sections import check_support, rank_bound, unequal

BANDS = ((7680, 9728, 99), (9728, 12288, 96), (12288, 16384, 95),
         (16384, 20000, 92), (20000, 32768, 89),
         (32768, 65536, 86), (65536, 2097152, 80))
GROUPS = (1, 12, 13, 14, 23, 24, 28, 29)
PATH = Path(__file__).with_name("section-cover.json")


def reference():
    if not (32**913 < 14180**331 and 14180**120 < 32**331 and BASES[32] == 14180):
        raise ArithmeticError("bad exponent bracket")
    if any(r**120 < d**331 for d, r in BASES.items() if d != 32):
        raise ArithmeticError("square reference bound")
    # For area A >= 18, 3A/2 >= (2A)^(331/360) by monotonicity.
    if (3*18)**360 < 2**360*(2*18)**331:
        raise ArithmeticError("rectangular tail")
    for x in range(1, 18):
        for y in range(1, 18//x+1):
            if hk(x, y)**360 < (2*x*y)**331:
                raise ArithmeticError("rectangular base")


@cache
def prices(t, weighted):
    def price(p):
        if p == 1:
            return blocks(t**3)
        if p <= 14:
            return rank_bound(p, t)
        prior = (shortened if p < 25 else centered).rank_bound(p, t)
        return min(prior, rank_bound(p, t)) if weighted else prior
    return tuple(map(price, GROUPS))


def core_cost(d, t, mix, weighted=True):
    if (d not in BASES or t < 1 or len(mix) != len(GROUPS) or min(mix) < 0
            or sum(p*i for p, i in zip(GROUPS, mix)) < BASES[d]):
        raise ArithmeticError("underfilled or invalid core")
    return sum(c*i for c, i in zip(prices(t, weighted), mix))


def rim(n, s, b, factors):
    """Price the three boxes, rotating their short axes to the middle."""
    if n <= s:
        if b or factors:
            raise ArithmeticError("unexpected rim")
        return 0
    if b < 1 or min(factors, default=1) < 1 or (b << len(factors)) < n-s:
        raise ArithmeticError("short rim")
    x, y = ceil_div(n, b), ceil_div(s, b)
    if not factors:
        pieces = x*x+x*y+y*y
    elif len(factors) == 1:
        if factors[0] != x:
            raise ArithmeticError("wrong HK side")
        pieces = hk(x, x)+hk(x, y)+hk(y, y)
    else:
        if prod(factors) < x:
            raise ArithmeticError("short HK product")
        pieces = 3*prod(hk(k, k) for k in factors)
    return pieces*blocks(b)


def verify(tables):
    reference()
    for p in GROUPS[1:]:
        check_support(p)
        if p in shortened.COEFFICIENTS:
            shortened.plan(p)
        elif p in centered.SUPPORTS:
            centered.certificate(p)
    if len(tables) != len(BANDS) or BANDS[-1][1] != 32*BANDS[-1][0]:
        raise ArithmeticError("incomplete bands")
    for (_, hi, pct), (lo, _, following) in zip(BANDS, BANDS[1:]):
        if hi != lo or following > pct:
            raise ArithmeticError("gap or weaker guarantee")
    for table, (lo, hi, pct) in zip(tables, BANDS):
        start = lo
        for a, end, charge, d, t, mix, b, factors in table:
            if (any(type(v) is not int for v in (a, end, charge, d, t, *mix, b, *factors))
                    or a != start or end <= start):
                raise ArithmeticError("bad interval")
            cost = core_cost(d, t, mix)+rim(end, d*t**3, b, factors)
            if charge != cost or not within(cost, start, pct):
                raise ArithmeticError(f"failed inequality at {start}")
            start = end
        if start < hi:
            raise ArithmeticError(f"early end at {start}")


def pack(t, weighted):
    """Minimum full-price cover of each outer rank by the specified groups."""
    charges = prices(t, weighted)
    j = 0
    for i, p in enumerate(GROUPS):
        if charges[i]*GROUPS[j] < charges[j]*p:
            j = i
    # Any GROUPS[j] other groups contain a nonempty subsequence of
    # total size divisible by GROUPS[j]. Replace it at no extra cost.
    cap = (GROUPS[j]-1)*max(GROUPS)
    table = [(0, (0,)*len(GROUPS))]
    for r in range(1, cap+1):
        c, k = min((table[max(0, r-p)][0]+charges[i], i) for i, p in enumerate(GROUPS))
        mix = list(table[max(0, r-GROUPS[k])][1])
        mix[k] += 1
        table.append((c, tuple(mix)))
    for d, r in BASES.items():
        k = max(0, ceil_div(r-cap, GROUPS[j]))
        c, z = table[max(0, r-k*GROUPS[j])]
        mix = list(z)
        mix[j] += k
        yield d*t**3, c+k*charges[j], d, t, tuple(mix)


@cache
def frontier(weighted):
    records = {}
    for t in range(4, 81):
        for s, cost, d, _, mix in pack(t, weighted):
            if s <= 2600000 and (s not in records or cost < records[s][1]):
                records[s] = (s, cost, d, t, mix)
    out = []
    for s in sorted(records, reverse=True):
        if not out or records[s][1] < out[-1][1]:
            out.append(records[s])
    return out[::-1]


@cache
def rectangle(x, depth):
    """A short list of possible HK tensor factors suffices for witnesses."""
    if depth == 1:
        return hk(x, x), (x,)
    if x <= 2:
        return hk(x, x)*2**(depth-1), (x,)+(1,)*(depth-1)
    return min((hk(k, k)*cost, (k,)+tail)
               for k in range(2, min(x, 2*isqrt(x)+2)+1)
               for cost, tail in [rectangle(ceil_div(x, k), depth-1)])


def add_rim(n, s):
    if n <= s:
        return 0, 0, ()
    best = None
    for j in range(7):
        start = ceil_div(n-s, 2**j)
        for b in range(start, start+min(20, 1+start//4)):
            factors = rectangle(ceil_div(n, b), j)[1] if j else ()
            item = rim(n, s, b, factors), b, factors
            if best is None or item < best:
                best = item
    return best


def candidate(n, weighted=True):
    return min((c+extra, d, t, mix, b, fs)
               for s, c, d, t, mix in frontier(weighted) if 17*n < 20*s < 25*n
               for extra, b, fs in [add_rim(n, s)])


def build(lo, hi, pct):
    records = frontier(True)
    table = []
    a = lo
    while a < hi:
        left, right = 0, len(records)
        while left+1 < right:
            mid = (left+right)//2
            if within(records[mid][1], a, pct):
                left = mid
            else:
                right = mid
        end, cost, d, t, mix = records[left]
        if end > a:
            plan = cost, d, t, mix, 0, ()
        else:
            # Heuristic search for a longer interval. Only accepted
            # endpoints matter, so no monotonicity assumption is needed.
            end, right = a, a+a//6
            while end+1 < right:
                mid = (end+right)//2
                trial = candidate(mid)
                if within(trial[0], a, pct):
                    end, plan = mid, trial
                else:
                    right = mid
            if end == a:
                raise ArithmeticError(f"missing witness at {a}")
        table.append((a, end, *plan))
        a = end
    return table


def covered(n, tables):
    if n < BANDS[0][0]:
        raise ValueError("below the theorem range")
    scale = multiplier = 1
    while n > scale*BANDS[-1][1]:
        scale *= 32
        multiplier *= 14180
    cost, row = min((row[2], row) for table in tables for row in table
                    if row[1]*scale >= n)
    return cost*multiplier, scale, row


def restricted_reference(limit):
    """Recursive square menu with either one or two coordinates peeled."""
    f = [0, 1]
    for n in range(2, limit+1):
        cost = min(r*f[ceil_div(n, d)] for d, r in BASES.items())
        cost = min(cost, f[-1]+n**3-(n-1)**3)
        if n > 2:
            cost = min(cost, f[-2]+hk(n, n)+hk(n, n-2)+hk(n-2, n-2))
        f.append(cost)
    return f


def asymmetric_costs(n):
    # Freeze the earlier block assignments on both sides. Reprice exactly
    # the same residual shapes, including a possible HK factorization.
    _, digits, rows, _, extras = asymmetric.schedule((n, "bilinear"), asymmetric.outer())
    residual = 0
    for (shape, _, _, old), count in extras.items():
        h, _, x = sorted(shape)
        best = old
        for depth in range(1, 7):
            start = ceil_div(h, 2**depth)
            for b in range(start, start+20):
                best = min(best, blocks(b)*rectangle(ceil_div(x, b), depth)[0])
        residual += count*best
    # In a shortened grid each undeleted, non-exceptional coordinate
    # contributes exactly t_j digit choices, including differenced axes.
    jobs = shortened.plan(23)[1]
    short = sum(prod(t for j, t in enumerate(digits) if not ((d | mask) >> j & 1))
                for d, (_, _, live) in jobs.items() for mask in live)
    old = min(short, asymmetric.aggregate_cost(digits))
    return residual+old, residual+min(old, unequal(rows, digits))


def matched(n, fallback):
    # Use identical core endpoints on both sides, even when their
    # respective frontiers differ. All packings are optimized separately.
    options = {}
    for t in range(4, 21):
        if 64*t**3*20 <= 17*n or 2*t**3*20 >= 25*n:
            continue
        for old, new in zip(pack(t, False), pack(t, True), strict=True):
            s, _, d = old[:3]
            if (new[0], new[2]) != (s, d):
                raise ArithmeticError("unmatched core")
            if 17*n < 20*s < 25*n:
                options[d, t] = old, new
    # Include the entire earlier noncubic search in both fallbacks.
    fallback = min(fallback, batch_compare.square(n, True, False, True)[0])
    best = [(fallback, "fallback")]*2
    if n in (4096, 6144):
        best = [min(best[k], (v, "unequal")) for k, v in enumerate(asymmetric_costs(n))]
    for (d, t), pair in options.items():
        if all(pair[k][1] >= best[k][0] for k in (0, 1)):
            continue
        extra, b, fs = add_rim(n, d*t**3)
        for k, (_, c, _, _, mix) in enumerate(pair):
            if c+extra < best[k][0]:
                best[k] = c+extra, str((d, t, mix, b, fs))
    return best


def comparison():
    orders = (1024, 1536, 2048, 3072, 4096, 4608, 6144, 7680, 8192,
              10000, 12288, 16384, 32768, 65536)
    f = restricted_reference(max(orders))
    print("order, square+peeling, weighted paired, saving %")
    for t in (11, 13, 14, 15, 16, 17, 32, 64):
        n = 2*t*t
        z = rank_bound(8, t)
        print(n, f[n], z, f"{100*(1-z/f[n]):.3f}")
    print("order, square+peeling, previous, weighted, saving vs previous %, witness")
    for n in orders:
        (old, prev), (new, plan) = matched(n, f[n])
        print(n, f[n], old, new, f"{100*(1-new/old):.3f}", prev, plan)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("orders", nargs="*", type=int)
    args = parser.parse_args()
    tables = ([build(*band) for band in BANDS] if args.regenerate
              else json.loads(PATH.read_text()))
    verify(tables)
    if args.regenerate:
        PATH.write_text("[\n"+",\n".join("  [\n"+",\n".join(
            "    "+json.dumps(row) for row in table)+"\n  ]" for table in tables)+"\n]\n")
    for table, (lo, hi, pct) in zip(tables, BANDS):
        print(lo, hi, pct, len(table), "intervals,", sum(r[6] > 0 for r in table), "rims")
    for n in args.orders:
        print(n, covered(n, tables))
    if args.compare:
        comparison()
