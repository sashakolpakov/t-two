"""Uniform matched saving for real, Cartesian and three-point square prices.

Check all three unbatched inductions and the square-grid estimates. Large
tables are generated one field at a time. No matrix entries are allocated.
The finite check in live_prices.py covers the small cores and practical orders.
"""
from broad_cover import METHODS, progression
from four_maps import REWEIGHTED, SHARED
from live_fibres import compact
from section_total import batch_counts, ceil
from transported import coefficients, options, prices
from weighted_cover import menu

START = 257
WIDTH = 1024
END = WIDTH*(START-1)
LAST = ceil(8*END, 7)
DEN = 10**7                   # universal target 1 / DEN
RATIO = 2000                  # unbatched target 1 / RATIO
DIGIT = 50
MAX_POINT = 2304


def check_bases():
    before = options(False, 4, four=SHARED)
    after = options(True, 4, four=REWEIGHTED)
    if max(o[0] for o in before) != WIDTH or len(before) != 179:
        raise ArithmeticError("composite base range")
    # Every step of the earlier 35-base recursions has an equally cheap
    # or cheaper representative without any transported order-two factors.
    plain = {d: (rank, a) for d, rank, a, _, j in before if j == 0}
    for scheme in ("original", "shared", "moved"):
        for d, rank, a in menu(scheme):
            if plain[d][0] != rank or plain[d][1] > a:
                raise ArithmeticError(f"missing {scheme} step at {d}")
    for old, new in zip(before, after, strict=True):
        d, rank, a, b, j = old
        if new != (d, rank, min(a, new[2]), b, j) or a > 53*(rank-d*d):
            raise ArithmeticError("map comparison")
    if not (RATIO*90 <= DEN and 21*53 >= 104 and 3*53 >= 2*53+5 and
            (8*START+7)**2 <= 2*(7*START)**2 and
            90*53 >= 4*104+9*36 and DIGIT >= 8 and 8*(START-1) <= MAX_POINT):
        raise ArithmeticError("tail constants")


def tests(name, old, new):
    f, g, w = old.value, new.value, old.width
    if any(x < y for x, y in zip(f[:END+1], g, strict=True)):
        raise ArithmeticError("nonmonotone change")
    low = min((10**6*(f[i]-g[i])//(f[i]+53*w*i*i), i) for i in range(START, END+1))
    high = max((ceil(10**6*f[ceil(8*i,7)], f[i]), i) for i in range(START, END+1))
    print(name, "window", START, END, "minimum ppm", low,
          "growth upper millionths", high, flush=True)
    if low[0]*RATIO < 10**6 or high[0] > 2*10**6:
        raise ArithmeticError("unbatched estimates")
    for method in METHODS:
        square(method, f, g, w)


def square(method, f, g, w):
    def original(t, k):
        _, r, a = batch_counts(method, t)
        return r*f[k]+w*a*k*k

    def allowance(t):
        p, r, a = batch_counts(method, t)
        return 530*r-8*a-424*p*t**6

    # Case 1, k >= 257. The unbatched point allowance pays for maps.
    for start in (4, 5):
        progression(start, 2, allowance)

    # Case 2, k <= 256 and t >= 50. Halve t, preserving capacity.
    for k in range(1, START):
        for start in range(DIGIT, DIGIT+4):
            progression(start, 4, lambda t: original(t, k)-original(ceil(t,2), 8*k))

    # Case 3, check each remaining pair. The search for an alternative
    # digit length keeps the method, group size and outer schedule fixed.
    choices = [(u**3, *compact(method, u)[1:]) for u in range(4, DIGIT+1)]
    changed = 0
    low = (DEN,)
    for t in range(4, DIGIT):
        p, r, a = batch_counts(method, t)
        _, r1, a1 = compact(method, t)
        if r != r1:
            raise ArithmeticError("unexpected point count")
        q = t**3
        for k in range(1, START):
            j = ceil(8*k, 7)
            bound = 2*original(t, j)+106*p*w*(j*q)**2
            price = original(t, k)
            trial = r*g[k]+w*a1*k*k
            if DEN*(price-trial) < 10*bound:
                best = min(r0*g[b]+w*a0*b*b for cap, r0, a0 in choices
                           if (b := ceil(k*q, cap)) <= MAX_POINT)
                changed += best < trial
                trial = best
            if DEN*(price-trial) < bound:
                raise ArithmeticError(f"grid gap at {method} {t} {k}")
            low = min(low, (10**9*(price-trial)//bound, t, k))
    print(method, "smaller alternative count", changed,
          "minimum ppb, digit length, point side", low, flush=True)


def main():
    coefficients()
    check_bases()
    old = prices(LAST, False, 4, four=SHARED)
    new = prices(END, True, 4, four=REWEIGHTED)
    tests("real", old, new)
    for encoded in (False, True):
        ref = prices(LAST, False, 4, old, encoded, four=SHARED)
        candidate = prices(END, True, 4, new, encoded, four=REWEIGHTED)
        tests("encoded" if encoded else "Cartesian", ref, candidate)
        del ref, candidate


if __name__ == "__main__":
    main()
