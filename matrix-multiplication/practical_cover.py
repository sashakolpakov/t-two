"""Check the real retained margin at every order 259..65536 and the complex induction.

The controls use the same 179 recursive steps and complete grid search.
At order four the first pays 700, the second shares proportional pairs
for 344, and the candidate also reweights the terms to reach 328.
"""
from broad_prices import Cores, MAX, ORDERS, compare, tail
from four_maps import SHARED, REWEIGHTED
from transported import options, prices
from weighted_cover import rim_minimum

SCALE = 10**6
START = 259
CORE_START = 257


def envelope(shift, four):
    table = prices(MAX, shift, 4, four=four)
    model = Cores(table, table, options(shift, 4, four=four))
    core = model.sweep()
    if not all(0 < core[i] <= table.value[i] and core[i-1] <= core[i]
               for i in range(1, MAX+1)):
        raise ArithmeticError("invalid whole-order bound")
    return model, core


def exact(data, n):
    model, core = data
    work, s, b = rim_minimum(model.table, n, core)
    if min(model.plans(s))[0] != core[s]:
        raise ArithmeticError(f"direct plan at {s} disagrees with sweep")
    return work, s, b


def check(ref, new, ppm):
    model, a = ref
    candidate, b = new
    if any(x < y for x, y in zip(model.f, candidate.f, strict=True)):
        raise ArithmeticError("more expensive rim tile")
    # If s is the optimizing reference core at n, then 7n <= 8s.
    # The whole-order envelope at min(MAX, floor(8s/7)) bounds its bill.
    low = min((SCALE*(a[s]-b[s])//a[min(MAX, 8*s//7)], s)
              for s in range(CORE_START, MAX+1))
    if low[0] < ppm:
        raise ArithmeticError(f"core comparison failed at {low}")
    last = 8*(CORE_START-1)//7
    lo = SCALE
    for n in range(START-1, last+1):
        old, revised = exact(ref, n), exact(new, n)
        if n < START:
            if old != revised or old[1:] != (256, 1):
                raise ArithmeticError("expected preceding rim tie")
            continue
        lo = min(lo, SCALE*(old[0]-revised[0])//old[0])
    if lo < ppm:
        raise ArithmeticError("short rim interval")
    print("core ppm and first minimizing side", low, "short rim ppm", lo, flush=True)


def real():
    tail()
    ref = envelope(False, None)
    shared = envelope(False, SHARED)
    final = envelope(True, REWEIGHTED)
    if any(a < b for a, b in zip(ref[1], shared[1], strict=True)):
        raise ArithmeticError("sharing raised a price")
    check(ref, final, 75)
    check(shared, final, 39)
    # Isolate the effect of reweighting at the two earlier real ties.
    for n, row_count, digit, k in ((8192, "12", 8, 4), (65536, "24", 14, 6)):
        for choice in (ref, shared, final):
            work, side, tile = exact(choice, n)
            if (side, tile) != (n, 0) or min(choice[0].plans(n)) != (
                    work, ("square", 4, 0, row_count, digit, k)):
                raise ArithmeticError("different real outer schedule")
        if shared[1][n]-final[1][n] != (SHARED-REWEIGHTED)*(n//4)**2:
            raise ArithmeticError("incorrect rescaling contribution")
    for n in sorted((258, 259, *ORDERS)):
        x, y, z = (exact(choice, n)[0] for choice in (ref, shared, final))
        print(n, x, y, z, f"{1-z/x:.5%}", f"{1-z/y:.5%}", flush=True)


def complex_bounds():
    from broad_cover import coefficients, rectangle_induction, verify
    coefficients()
    rectangle_induction()
    verify(4, reference_four=SHARED, revised_four=REWEIGHTED)


def complex_prices():
    tail()
    orders = sorted((*ORDERS, 21297, 21504, 59319))
    ref = compare(orders, 4, False, "complex", four=SHARED)
    coord = compare(orders, 4, False, "converted", four=SHARED)
    final = compare(orders, 4, True, "converted", four=REWEIGHTED)
    for n in orders:
        a, b, c = (result[n][0] for result in (ref, coord, final))
        if not (a >= b >= c and 10000*(a-c) >= 2*a):
            raise ArithmeticError(f"unexpected price at {n}")
        print(n, a, b, c, f"{1-c/a:.5%}", f"{1-c/b:.5%}", final[n][1:])


if __name__ == "__main__":
    from argparse import ArgumentParser
    tasks = {"real": real, "complex": complex_bounds, "prices": complex_prices}
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=tasks, default="real", nargs="?")
    tasks[parser.parse_args().check]()
