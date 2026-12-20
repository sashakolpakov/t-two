"""Uniform comparison when both schedules may peel a rim up to one eighth of the side."""
from functools import cache

from arithmetic_cover import COMPLEX, REAL, FLEX
import sparse_grid

LIMIT = 20000
SCALE = 10**6
# Integer endpoints and savings in basis points.
CASES = ((FLEX, 10000), (REAL, 13500), (COMPLEX, 7500))


def ceil_div(n, b):
    return (n+b-1)//b


@cache
def lower_table(model, limit=LIMIT):
    """Lower bound on cost per area for thickness h, scaled down to integers."""
    charges = [0]+[model.reference(b)[0] for b in range(1, limit+1)]
    price = [0]*(limit+1)
    per_volume = SCALE*charges[1]
    for b in range(1, limit+1):
        per_volume = min(per_volume, (SCALE*charges[b])//b**3)
        price[b] = per_volume*b
    per_area = SCALE*charges[-1]
    for b in range(limit, 0, -1):
        per_area = min(per_area, (SCALE*charges[b])//b**2)
        price[b] = min(price[b], per_area)
    # Rounding a running minimum can introduce downward steps. The suffix
    # minimum is a nondecreasing minorant, sufficient for the interval proof.
    for h in range(limit-1, 0, -1):
        price[h] = min(price[h], price[h+1])
    return price, charges


def floor_at(n, price, charges):
    if not 1 <= n <= LIMIT:
        raise ValueError("order outside finite window")
    return min(SCALE*charges[n-h]+(n*n+n*(n-h)+(n-h)**2)*price[h]
               for h in range(1+n//8))//SCALE


def rim(model, n, s, b, upper=False):
    """Sizes n, s and b are the order, core side and tile side."""
    if not (0 < b <= n and 0 < s < n and 7*n <= 8*s):
        raise ValueError("invalid split")
    a, l, u = (ceil_div(x, b) for x in (n, s, n-s))
    products = u*(a*a+a*l+l*l)
    additions = products*b*b
    if not upper:
        # First terms of block sums are copies. The final merge costs n^2.
        additions += n*n-b*b*(a*a+u*(a+l))
    return products*model.reference(b)[0]+model.width*additions


def cover_one(model, n, budget, anchors=None):
    """Select a sufficient endpoint or extend a smaller circuit by three boxes."""
    best = (n-1, 0, 0, 0)
    if anchors is None:
        anchors = model.anchors()
    for s, cost, *_ in anchors:
        if cost > budget:
            break
        if s >= n:
            best = (s, s, 0, cost)
            continue
        if 8*s < 7*max(n, best[0]+1):
            continue
        # Candidate generation only. The lower bound covers arbitrary b <= n.
        for b in range(1, min(4096, s//5)+1):
            hi = 8*s//7
            lo = best[0]+1
            if lo > hi:
                break
            if cost+rim(model, lo, s, b, True) > budget:
                continue
            while lo < hi:
                mid = (lo+hi+1)//2
                if cost+rim(model, mid, s, b, True) <= budget:
                    lo = mid
                else:
                    hi = mid-1
            best = lo, s, b, cost+rim(model, lo, s, b, True)
    return best


@cache
def finite(model, start):
    price, charges = lower_table(model)
    intervals = []
    a = start
    while a < LIMIT:
        bound = floor_at(a, price, charges)
        end, s, b, work = cover_one(model, a, 199*bound//200)
        if end < a or not (b == 0 and end == s or 1 <= b <= a and s < a and 7*end <= 8*s):
            raise ArithmeticError(f"missing interval at {a}")
        size, cost, d, p, t, k = model.find(s)
        if s != size or cost != model.schedule(d,p,t,k)[1]:
            raise ArithmeticError("invalid core")
        if b:
            cost += rim(model, end, s, b, True)
        if work != cost or 200*cost > 199*bound:
            raise ArithmeticError("failed price certificate")
        intervals.append((a, min(end,LIMIT-1), s, b, cost, bound))
        a = end+1
    return tuple(intervals)


def upper_reference(model):
    """For all n >= 15000, F(n) <= 5/4 w lambda n^omega."""
    a = 15000
    count = 0
    while a < 32*15000:
        b = 101*a//100
        work = model.reference(b)[0]
        lhs = 4*model.denominator*(work+14*model.width*b*b)
        rhs = 5*model.numerator*model.width
        if lhs**331 > rhs**331*a**913:
            raise ArithmeticError("reference upper bound failed")
        a = b
        count += 1
    return count


def exact_reference(model, n, limit=LIMIT):
    """Return the minimum over every eligible core and tile side."""
    if not 1 <= n <= limit:
        raise ValueError("increase the price table limit")
    price, charges = lower_table(model, limit)
    best = charges[n], n, 0
    for s in range(n-n//8, n):
        budget = best[0]-charges[s]
        h = n-s
        area = n*n+n*s+s*s
        if area*price[h] >= SCALE*budget:
            continue
        for b in range(1, n+1):
            if ceil_div(h,b)*charges[b]*area >= b*b*budget:
                continue
            cost = charges[s]+rim(model, n, s, b)
            if cost < best[0]:
                best = cost, s, b
                budget = cost-charges[s]
    return best


def compare(model, n, limit=LIMIT):
    ref, side, tile = exact_reference(model, n, limit)
    # Start with the full padded schedule and offer the certificate split.
    end, price, *_ = model.find(n)
    plan = (price, end, 0)
    start = next(lo for m, lo in CASES if m == model)
    if start <= n < LIMIT:
        for lo, hi, s, b, *_ in finite(model, start):
            if lo <= n <= hi and b:
                plan = min(plan, (model.find(s)[1]+rim(model,n,s,b), s, b))
    print(f"n={n} reference={ref} core={side} tile={tile}, "
          f"batch={plan[0]} core={plan[1]} tile={plan[2]}, saving {1-plan[0]/ref:.5%}")


def verify(model, start, verbose=False):
    model.check_floor()
    model.finite()
    model.infinite()
    windows = upper_reference(model)
    rows = finite(model, start)
    print(f"Rim: {start}..{LIMIT-1}, {len(rows)} intervals; {windows} reference intervals")
    if verbose:
        print("start end core tile upper-cost lower-reference")
        for row in rows:
            print(*row)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-intervals", action="store_true")
    parser.add_argument("orders", type=int, nargs="*", help="also minimize reference at these orders")
    args = parser.parse_args()
    if any(n < 1 or n > LIMIT for n in args.orders):
        parser.error(f"point comparisons accept orders from 1 through {LIMIT}")
    sparse_grid.certificate(14)
    for model, start in CASES:
        print("Complex with 3M" if model.allow_3m else "Real" if model.width == 1 else "Direct complex")
        verify(model, start, args.print_intervals)
        for n in args.orders:
            compare(model, n)
