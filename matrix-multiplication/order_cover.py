"""Finite, integer-only interval certificates for centered bilinear schemes."""
from functools import cache

from centered import certificate, rank_bound
from counts import BASE_PRODUCTS


# Published LITA odd bases and the separately listed ternary 11 scheme.
BASES = {d:r for d,r in BASE_PRODUCTS.items() if d <= 64}
BASES.update({d:(2*d**3+21*d**2+28*d-33)//6 for d in range(9,32,2)})
BASES[11] = 872
LOWER_NUM, LOWER_DEN = 913, 331


def ceil_div(n, d):
    return (n+d-1)//d


@cache
def blocks(n):
    """Standard bilinear padding and composition for a small fringe block."""
    if n == 1:
        return 1
    return min(r*blocks(ceil_div(n,d)) for d,r in BASES.items())


@cache
def anchors():
    """Cost and construction at the nondominated fully padded endpoints."""
    entries = []
    for d in sorted(x for x in BASES if x >= 3):
        r = BASES[d]
        for t in range(7,75):
            a, b = rank_bound(24,t), rank_bound(29,t)
            cost,i,j = min((i*a+j*b,i,j)
                           for i in range(ceil_div(r,24)+1)
                           for j in [max(0,ceil_div(r-24*i,29))])
            entries.append((d*t**3,cost,d,t,i,j))
    best = []
    for item in sorted(entries,key=lambda z:(-z[0],z[1])):
        if not best or item[1] < best[-1][1]:
            best.append(item)
    return best[::-1]


def fringe(n, core, width):
    """Three disjoint rectangular products, padded to one common block size."""
    if n <= core:
        return 0
    a, b, h = (ceil_div(x,width) for x in (n,core,n-core))
    return h*(a*a+a*b+b*b)*blocks(width)


def within(cost, start, percent):
    """Test cost <= (percent/100)*start^(913/331) with integer powers."""
    return (100*cost)**LOWER_DEN <= percent**LOWER_DEN * start**LOWER_NUM


def window(lo, hi, percent):
    """Cover [lo,hi] as real orders before rounding, using one cost per interval."""
    start = lo
    intervals = []
    while start < hi:
        bound = percent**LOWER_DEN * start**LOWER_NUM
        def ok(cost):
            return (100*cost)**LOWER_DEN <= bound

        # An integer binary search for the budget, so all later tests are cheap.
        a, b = 0, start**3
        while a+1 < b:
            m = (a+b)//2
            if ok(m):
                a = m
            else:
                b = m
        allowed = a
        best = (start,0,None,0)
        for base in anchors():
            core,cost = base[:2]
            if cost > allowed:
                break
            if core > start:
                best = (core,cost,base,0)
        if best[0] == start:
            # A fringe only has to bridge gaps between successive padded sizes.
            for base in anchors():
                core,cost = base[:2]
                if core > start or cost > allowed:
                    break
                if core*10 < 9*start:
                    continue
                for width in range(1, min(2048, start//5)+1):
                    remaining = allowed-cost
                    if fringe(best[0]+1,core,width) > remaining:
                        continue
                    a, b = best[0]+1, 2*start
                    while a+1 < b:
                        m = (a+b)//2
                        if fringe(m,core,width) <= remaining:
                            a = m
                        else:
                            b = m
                    best = (a, cost+fringe(a,core,width),base,width)
        if best[0] == start:
            raise ArithmeticError(f"no covering interval at {start} for {percent}%")
        end,cost,base,width = best
        intervals.append((start,end,cost,base,width))
        start = end
    return intervals


# Each row also supplies its own continuation to all larger orders through
# the rows after it. The final upper endpoint is 32 times its lower endpoint.
BANDS = ((10000,12288,99), (12288,16384,98), (16384,32768,95),
         (32768,65536,92), (65536,100000,90), (100000,3200000,86))


def make_cover():
    return [window(*band) for band in BANDS]


def verify_cover(tables):
    """Verify each finite witness. Does not require optimization or a log."""
    if not (32**913 < 14180**331 and 14180**120 < 32**331):
        raise ArithmeticError("invalid exponential bracket")
    if len(tables) != len(BANDS) or BANDS[-1][1] != 32*BANDS[-1][0]:
        raise ArithmeticError("incomplete scale window")
    for (_,hi,pct),(lo,_,next_pct) in zip(BANDS,BANDS[1:]):
        if hi != lo or pct < next_pct:
            raise ArithmeticError("gap or weakening at a band boundary")
    for table,(lo,hi,pct) in zip(tables,BANDS):
        start = lo
        for a,b,c,base,width in table:
            core,cost,d,t,i,j = base
            if (start != a or b <= a or min(i,j,width)<0 or t<1 or
                    core != d*t**3 or 24*i+29*j < BASES[d]):
                raise ArithmeticError(f"invalid interval or batch sizes at {a}")
            if cost != i*rank_bound(24,t)+j*rank_bound(29,t):
                raise ArithmeticError("wrong aggregate count")
            if b > core and not width:
                raise ArithmeticError("missing fringe")
            if c != cost+fringe(b,core,width) or not within(c,a,pct):
                raise ArithmeticError(f"failed arithmetic bound at {a}")
            start = b
        if start < hi:
            raise ArithmeticError(f"band ends too early at {start}")


def plan(n, tables):
    """Return a valid bilinear construction. Minimize over the stored witnesses."""
    if n < BANDS[0][0]:
        raise ValueError("the interval theorem starts at 10000")
    scale, factor = 1, 1
    while n > scale*BANDS[-1][1]:
        scale *= 32
        factor *= 14180
    # A circuit at b covers any smaller order by padding. A fringe, if
    # needed, can also be shortened to ceil(n/scale).
    return min((factor*(base[1]+fringe(ceil_div(n,scale),base[0],width)),
                scale,base,width)
               for table in tables for a,b,c,base,width in table if b*scale >= n)


def compare_previous(tables):
    """Compare with the specific counts.py menu at commit 820638b."""
    from counts import CORRECTION_COUNT, lita_cost, shared_cost, upper_bound

    # All pure outer ranks are at least d^omega. At 32 equality holds.
    for d,r in BASES.items():
        if d != 32 and r**120 < d**331:
            raise ArithmeticError(f"base comparison failed at {d}")
    if not 18**29 > 2**120:
        raise ArithmeticError("invalid large leaf threshold")

    def leaf_bound(count, k, pct):
        if (100*count)**120 < pct**120*k**331:
            raise ArithmeticError(f"failed {pct} percent bound, k={k}")

    for k in range(1,18):
        h = k*(k-1)//2
        leaf_bound(k*k+k*h,k,86)
        leaf_bound(k*k+(k+1)*h,k,98)
        for d,u in CORRECTION_COUNT.items():
            leaf_bound(shared_cost(BASE_PRODUCTS[d],u,k),d*k,98)
    # Through order 100,000 at most three 32-levels occur. A further
    # optional Lille factor reduces the scalar width from k to k/4.
    for m in range(1,4):
        for k in range(1,69):
            if (100*lita_cost(m,k))**120 < (98*14180**m)**120 * k**331:
                raise ArithmeticError("LITA leaf comparison failed")
    # Retain the actual Lille correction counts until its rank overhead
    # alone pays for the worst possible private leaf.
    check_lille_powers(leaf_bound)

    # No extrapolation from sampling for the remaining short interval.
    for a,b,c,_,_ in tables[0]:
        for n in range(a,min(12288,b)+1):
            if c >= upper_bound(n,True)[0]:
                raise ArithmeticError(f"previous construction at {n} was cheaper")


def check_lille_powers(leaf_bound):
    from counts import shared_cost

    m = 2
    while (86*48**m)**120 < 98**120*(4**m)**331:
        for k in range(1,18):
            leaf_bound(shared_cost(48**m,46**m,k),4**m*k,98)
        m += 1


def selected(n):
    """Cheapest fully padded 24/29 anchor, without the interval requirement."""
    return next(base for base in anchors() if base[0]>=n)


def main():
    import argparse
    import json
    from pathlib import Path

    path = Path(__file__).with_name("order-cover.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate", action="store_true",
                        help="rebuild and check the finite witness list before saving")
    parser.add_argument("orders", nargs="*", type=int)
    args = parser.parse_args()
    for p in (24,29):
        certificate(p)
    tables = make_cover() if args.regenerate else json.loads(path.read_text())
    verify_cover(tables)
    compare_previous(tables)
    if args.regenerate:
        lines = [",\n".join("    "+json.dumps(item) for item in table) for table in tables]
        path.write_text("[\n  [\n"+"\n  ],\n  [\n".join(lines)+"\n  ]\n]\n")
    for (lo,hi,pct),table in zip(BANDS,tables):
        print(f"{lo}..{hi}, {len(table)} intervals, "
              f"{sum(bool(t[-1]) for t in table)} fringes, at most {pct}%")
    for n in args.orders or (10000,12288,16384,32768,65536,100000):
        c,scale,(core,_,d,t,i,j),width = plan(n,tables)
        block = width if ceil_div(n,scale)>core else 0
        print(f"n={n}, count {c}, scale {scale}, core {core}, d={d}, t={t}, "
              f"batches ({i},{j}), fringe block {block}")


if __name__ == "__main__":
    main()
