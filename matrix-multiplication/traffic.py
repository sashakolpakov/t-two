"""Count accesses in the matched Metal code and a grouped schedule.

This reads coefficient metadata only. Counts are source-level complex
element accesses before caching, register allocation and compiler changes.
"""
import argparse
from collections import Counter
from fractions import Fraction

import numpy as np

from counts import lita_cover
from matched_tables import build


def blocking(n):
    """Return outer Strassen levels, LITA32 levels and paired leaf width."""
    if n <= 32:
        raise ValueError("the grouping theorem requires n > 32")
    m = ((n-1).bit_length()-1)//5
    s = 32**m
    k = (n+s-1)//s
    if n < 512 or 16*s*k <= 17*n:
        return 0, m, k
    power = (n-1).bit_length()-5
    m, j = divmod(power, 5)
    s = 2**power
    return j, m, (n+s-1)//s


def check_padding(a, b, floor, rank):
    adjusted = a + Fraction(12*1024, rank)
    x = Fraction(64,31)
    bound = floor*(2*x+b)/(adjusted*x+646)
    if adjusted*b >= 1292 or bound <= Fraction(1,2000):
        raise ArithmeticError("uniform bound fails after padding adjustment")
    for n in range(33, 131073):
        j, m, k = blocking(n)
        padded = 2**j * 32**m * k
        if not (0 <= j <= 4 and m >= 1 and 2 <= k <= 32 and n <= padded):
            raise ArithmeticError(f"invalid blocking at {n}")
        if n >= 512 and 16*padded > 17*n:
            raise ArithmeticError(f"padding limit exceeded at {n}")
        if n in (1025, 2050, 4097, 8193):
            print(f"n={n}, padded {padded}, Strassen {j}, LITA {m}, leaf {k}")
    print("uniform real operation saving after padding adjustment", bound, float(bound))


def real_cost_bounds(tables, widths, rank, hist, reads, saved_forms, omitted):
    """Ordinary real arithmetic. Do not count GPU instructions or cycles."""
    axes = ("L", "S", "U", "L", "S", "V", "Wt", "St", "Lt")
    nnz = sum((len(tables[t])-int(tables[t][0]))//3 for t in axes)
    if rank != 14180 or nnz != 175713 or min(min(row) for row in widths) < 2:
        raise ArithmeticError("the sparse maps differ from the cost proof")
    # The normalized sum over the linear maps is a finite geometric series.
    a = 12 + Fraction(4*nnz, rank-1024)
    b = 2 - Fraction(32, 717)
    floor = Fraction(rank-lita_cover(1, False), rank)
    bounds = []
    for k in range(2,33):
        h = k*(k-1)//2
        bounds.append(floor*(2*k*k + b*h)/(a*k*k + (20*k+6)*h))
    worst = min(bounds)
    if worst != Fraction(222398891, 423470268615) or worst <= Fraction(1,2000):
        raise ArithmeticError("uniform bound changed")
    print("uniform real operation saving at least", worst, float(worst))
    check_padding(a, b, floor, rank)
    # At depth two we can use the exact widths and consumer counts.
    duplicate = rank**2 - sum(hist.values())
    pure_gain = 6*(duplicate+omitted) - 2*reads - 18*omitted
    for k in (2,3,4):
        h = k*(k-1)//2
        baseline = (rank**2*(12*k*k + (20*k+6)*h) +
                    4*nnz*(1024+rank)*k*k)
        gain = 2*(saved_forms-duplicate)*k*k + h*pure_gain
        if gain <= baseline*worst:
            raise ArithmeticError("two-level savings below uniform bound")
        print(f"n={1024*k}, ordinary real ops, baseline at most {baseline}, "
              f"save at least {gain}, {gain/baseline:.6%}")


def analyze(tables, sides, ratios):
    if not np.all(abs(ratios) == 1):
        raise ArithmeticError("expected unit signs")
    offsets = [tables[key] for key in ("U","V")]
    widths = [np.diff(row[:row[0]])//3 for row in offsets]
    # Components with identical features can be counted in one step.
    buckets = Counter()
    rank = len(sides)
    for i, (_, l, r, u, v, du, dv) in enumerate(sides.tolist()):
        key = (l, r, (i == u, i == v), (du,dv), i >= rank-10, i == rank-1,
               (int(widths[0][i]),int(widths[1][i])))
        buckets[key] += 1
    hist = Counter()
    saved_forms = extra_forms = base_forms = reads = writes = omitted = 0
    for (l,r,rep,deg,trace,last,_),nx in buckets.items():
        for (ll,rr,rep2,deg2,trace2,last2,width),ny in buckets.items():
            side = int(l*ll >= r*rr)  # 0 left, 1 right
            n = nx*ny
            size = deg[side]*deg2[side]
            special = trace or trace2 or size > 1
            base_forms += n*sum(width)
            if special:
                reads += n
            if rep[side] and rep2[side]:
                hist[size] += n
                if special:
                    writes += n
                    if last or last2:
                        omitted += n
                    else:
                        extra_forms += n*width[side]
            else:
                saved_forms += n*width[side]
    if (sum(hist.values()) != lita_cover(2, False) or
            sum(d*n for d,n in hist.items()) != rank**2 or
            omitted != lita_cover(2,False)-lita_cover(2)):
        raise ArithmeticError("group sizes disagree with cover counts")
    print("endpoint groups by number of consumers",dict(sorted(hist.items())))
    print("cache reads, writes, reconstructions per pair",reads,writes,omitted)
    print("form widths, total, repeated, extra pass",base_forms,saved_forms,extra_forms)
    for k in (2,3,4):
        h = k*(k-1)//2
        independent = base_forms*k*k
        measured = independent + extra_forms*2*h
        grouped = independent - saved_forms*k*k
        cache = (reads+writes+7*omitted)*h
        print(f"n={1024*k}, independent {independent}, shared {measured}, "
              f"grouped {grouped}, q cache {cache}, {cache*16/2**30:.3f} GiB")
    real_cost_bounds(tables, widths, rank, hist, reads, saved_forms, omitted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", help="archive produced by matched_tables.save")
    args = parser.parse_args()
    if args.tables:
        with np.load(args.tables, allow_pickle=False) as z:
            analyze(z,z["sides"],z["ratios"])
    else:
        analyze(*build())
