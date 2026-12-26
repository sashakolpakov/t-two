"""Shared weighted arithmetic on the permuted 16-group block cycle.

Run Python 3.10+ with no dependencies:
    python3 -B -S weighted_cycle.py | cmp - weighted-cycle.csv

One row per stored block side L. The support is identical for every method.
Use the uncut grids of harmonic §§16.1 and 20.6 with even t and 2*t*t dividing L.
Their exact real operation budgets include all nonunit scales. The timings
elsewhere in this directory used other circuits. Width 8192 is an extension.

For Q=2*t*t and b=L/Q, put V equal to the unscaled input map price. The
test map already pays R-Q² for transposition. Its point sign is common to
all paths at a destination. Adding the transformed products there before
recovery gives a cost per cycle group of

    b² [8*b*R + 7*V + 2*eA + 2*eB + 3*eZ - 3*Q²].

The column weighted_dense_ops prices one isolated L-by-L product using
the same grid chosen for shared execution. The remaining cost columns
price the whole sparse graph. Percentages use the named baseline and
round down to four decimals. Leaf bytes assume full FP32 materialization
of the two encoded input arrays and all accumulated gates. They exclude
map scratch, original arrays and indices. No memory limit is imposed.
"""
from collections import Counter
import csv
from math import isqrt
from random import Random
import sys

GROUPS = 16
SIDES = (512, 1024, 1536, 1792, 2048, 2176, 2304, 2432, 2560, 2688, 2816, 2944, 3072, 4096, 8192)


def layout(seed):
    """Rebuild the sorted support of bsr_cuda.geometry and count actual uses."""
    rng = Random(seed)
    row, inner, column = (rng.sample(range(GROUPS), GROUPS) for _ in range(3))

    def edges(x, y):
        return sorted((x[i], y[(i+k) % GROUPS]) for i in range(GROUPS) for k in (0, 1))

    a, b = edges(row, inner), edges(inner, column)
    paths = [(i,h,j) for i,h in a for k,j in b if k == h]
    c = Counter((i,j) for i,_,j in paths)
    assert Counter(c.values()) == {1: 2*GROUPS, 2: GROUPS}
    assert Counter((i,h) for i,h,_ in paths) == {p: 2 for p in a}
    assert Counter((h,j) for _,h,j in paths) == {p: 2 for p in b}
    return len(a), len(b), len(paths), len(c)


def cost(graph, u, r, left, right, recovery):
    """Count classical dots, same-gate accumulation and one map per block."""
    a, b, paths, outputs = graph
    dots = paths*r*(2*u-1)
    merges = (paths-outputs)*r
    maps = a*left + b*right + outputs*recovery
    return (dots+merges+maps)*u*u


def weighted(graph, side, t):
    """Map coefficients in increasing powers of t-1, harmonic §16.1."""
    q = 2*t*t
    b, rem = divmod(side, q)
    assert rem == 0 and t >= 4 and t % 2 == 0
    # Choose ordinary signs with imbalance m. All m > 1 cost the same.
    m = 3 if t <= 16 else 5
    z = t-1
    assert 1 < m <= z and (z-m) % 2 == 0

    def poly(*coefficients):
        return sum(c*z**i for i,c in enumerate(coefficients))

    r = poly(16,168,372,312,114,18,1)
    joins = poly(0,104,364,376,146,22,1)
    v = joins + 4*z*poly(2,20,17,4) - 2*z*z*((z+2)**2-2)
    ea = poly(8,80,68,16)
    eb = poly(12,124,140,56,4)
    ez = poly(8,96,136,48,4)
    maps = (v+ea, v+eb, v+ez+r-q*q)
    dense = cost((1,1,1,1), b, r, *maps)
    assert dense == b*b*(2*b*r+3*v-q*q+poly(28,300,344,120,8))
    total = cost(graph, b, r, *maps)
    assert total == GROUPS*b*b*(8*b*r+7*v+2*ea+2*eb+3*ez-3*q*q)
    return dict(weighted_ops=total, t=t, m=m, leaf=b, gates=r,
                alpha=maps[0], beta=maps[1], gamma=maps[2],
                weighted_dense_ops=dense,
                weighted_leaf_bytes=4*7*GROUPS*r*b*b)


def signed(graph, side, depth):
    u, rem = divmod(side, 2**depth)
    assert rem == 0
    r = 7**depth
    stages = (r-4**depth)//3
    return cost(graph, u, r, 5*stages, 5*stages, 8*stages)


def compare(graph, side):
    # Search the exactly divisible, uncut weighted grids with m > 1.
    choices = [weighted(graph,side,t) for t in range(4,isqrt(side//2)+1,2)
               if side % (2*t*t) == 0]
    grid = min(choices, key=lambda row: row["weighted_ops"])
    direct = signed(graph,side,0)
    assert direct == GROUPS*(8*side-3)*side**2
    # For these widths a full three-level signed bill also fits two strips.
    assert side % 16 == 0
    hs2 = signed(graph,side,3)
    assert hs2 == cost(graph,side//8,343,465,465,744)
    best, depth = min((signed(graph,side,j),j) for j in range(side.bit_length())
                      if side % 2**j == 0)
    # D2 on the leading square with direct evaluation of every remaining
    # path. The direct core difference accounts for the inner fringe sums.
    f = side//20*20
    d2 = cost(graph,f//20,3990,11309,10856,11946) + direct-signed(graph,f,0)
    assert direct-d2 == GROUPS*(1604*f-69398)*(f//20)**2

    independent = graph[2]*grid["weighted_dense_ops"] + (graph[2]-graph[3])*side**2
    def saved(reference):
        value = (reference-grid["weighted_ops"])*1_000_000//reference
        return f"{'-' if value < 0 else ''}{abs(value)//10000}.{abs(value)%10000:04d}"

    return dict(order=GROUPS*side, block=side, **grid, direct_ops=direct,
                d2_core=f, d2_with_fringe_ops=d2, hs2_ops=hs2,
                signed_depth=depth, signed_leaf=side//2**depth, best_signed_ops=best,
                vs_direct_pct=saved(direct), vs_d2_pct=saved(d2),
                vs_hs2_pct=saved(hs2), vs_best_signed_pct=saved(best),
                independent_ops=independent, sharing_pct=saved(independent))


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    graph = layout(20261222)
    assert graph == layout(20261223) == (32,32,64,48)
    # Isolated-grid bills from the independent §16.3 comparison.
    for side,t,price in ((1024,16,967265572), (2048,16,5915133392),
                         (4096,16,40029102400), (8192,32,274957084112)):
        assert weighted(graph,side,t)["weighted_dense_ops"] == price
    rows = [compare(graph,side) for side in SIDES]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
