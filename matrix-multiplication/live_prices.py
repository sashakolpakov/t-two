"""All practical orders with the three-point coordinates on both sides.

Use exact core prices to certify every rim at once. Re-evaluate the chosen
schedules independently at the tabulated orders, including the earlier ties.
"""
from broad_prices import MAX, ORDERS, envelope, tail
from four_maps import REWEIGHTED, SHARED
from live_cover import DEN, START
from live_fibres import compact, revised, savings
from weighted_cover import rim_minimum

SAMPLES = sorted((*ORDERS, 21504, 59319))
# First strict whole core, first strict rim comparison, floor in units of 1e-7.
BOUNDS = {"real": (257, 259, 512), "converted": (161, 165, 255)}


def price(data, n):
    table, core, normal, inner = data
    work, s, b = rim_minimum(table, n, core)
    cost, plan = min(normal.plans(s))
    if inner is not None:
        alt, route = min(inner.plans(s))
        if alt+9*s*s < cost:
            cost, plan = alt+9*s*s, ("E", *route)
    if cost != core[s]:
        raise ArithmeticError("core reconstruction")
    return work, s, b, plan


def verify(field, ref, new):
    start, first, target = BOUNDS[field]
    old, a, _, _ = ref
    revised_table, b, _, _ = new
    if MAX < 8*3*(START-1)//7 or target < 1:
        raise ArithmeticError("missing small orders in induction")
    for s in range(1, MAX+1):
        if not (0 < b[s] <= a[s] <= old.value[s] and b[s] <= revised_table.value[s]
                <= old.value[s] and a[s-1] <= a[s] and b[s-1] <= b[s]):
            raise ArithmeticError(f"nonmonotone envelope or tile at {s}")
    floor = min((DEN*(a[s]-b[s])//a[min(MAX, 8*s//7)], s) for s in range(start, MAX+1))
    if floor[0] < target:
        raise ArithmeticError(f"practical core bound {floor}")
    # Check every smaller order and record all ties, including orders below
    # the strict range. No large-core assumption is used at those orders.
    last = 8*(start-1)//7
    ties = []
    short = (DEN,)
    for n in range(1, last+1):
        x = rim_minimum(old, n, a)[0]
        y = rim_minimum(revised_table, n, b)[0]
        if y > x:
            raise ArithmeticError("more expensive circuit")
        if x == y:
            ties.append(n)
        if n >= first:
            short = min(short, (DEN*(x-y)//x, n))
    if ties[-1] != first-1 or short[0] < target:
        raise ArithmeticError(f"wrong first order {field} {short}")
    print(field, "bound in 1e-7 units and side", floor, "short interval", short,
          "ties", len(ties), "last tie", ties[-1], flush=True)


def sample(field, ref, middle, new):
    for n in sorted((*SAMPLES, BOUNDS[field][1]-1, BOUNDS[field][1])):
        before, mid, after = (price(data, n) for data in (ref, middle, new))
        x, y, z = before[0], mid[0], after[0]
        if not x >= y >= z:
            raise ArithmeticError("lost option")
        if field == "converted" and n in (21504, 59319):
            p, t, k, d, groups = (14, 8, 7, 6, 11) if n == 21504 else (23, 13, 9, 3, 1)
            expected = (n, 0, ("E", "square", d, 0, str(p), t, k))
            if before[1:] != expected or mid[1:] != expected or after[1:] != expected:
                raise ArithmeticError("tie schedule changed")
            if x != y or x-z != 2*k*k*groups*sum(savings(p, t)):
                raise ArithmeticError("did not isolate the fibre saving")
        print(field, n, x, y, z, f"{1-z/x:.6%}", f"{1-z/y:.6%}", after[1:], flush=True)


def check(field, report):
    ref = envelope(MAX, 4, False, field, four=SHARED)
    new = envelope(MAX, 4, True, field, four=REWEIGHTED, maps=(compact, revised))
    verify(field, ref, new)
    if report:
        middle = envelope(MAX, 4, True, field, four=REWEIGHTED)
        sample(field, ref, middle, new)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="also reconstruct the three prices")
    args = parser.parse_args()
    tail()
    tail(compact)
    for mode in BOUNDS:
        check(mode, args.report)
