"""Compare three grid policies, with identical point and outer prices.

All arms use the new HK, order-four and closing circuits and share paths.
Both grid arms may precompose the same common binary basis changes.
Default checks the saved TSV. Use --report to regenerate it on stdout.
"""
import argparse
from bisect import bisect_left, bisect_right
import csv
from fractions import Fraction
from io import StringIO
from pathlib import Path
import sys

import aligned_maps
from batch_only import covers, density, DEN, SCALE
from grid_reuse import FIELDS, N, NAMES, build
from path_prices import endpoints, tables
from weighted_cover import rim_minimum


def boxed(table, p, n):
    """Exact common-tile minimum with a lower bound per interval of tiles."""
    f, w = table.value, table.width
    best = (f[n], n, 0)
    for h in range(1, n//8+1):
        s = n-h
        fixed = f[s]+w*n*n
        if (n*n+n*s+s*s)*p[h] >= SCALE*(best[0]-fixed):
            continue
        # At tile h the rim is only one tile thick.
        a,l = (n-1)//h+1,(s-1)//h+1
        best = min(best, (fixed+(a*a+a*l+l*l)*f[h]+w*h*h*(a+l)*(l-1),s,h))
        todo = [(1,n)]
        while todo:
            lo,hi = todo.pop()
            a,l,u = (n-1)//hi+1,(s-1)//hi+1,(h-1)//hi+1
            products = u*(a*a+a*l+l*l)
            merges = (u-1)*a*a+u*(a+l)*(l-1)
            floor = fixed+products*f[lo]+w*merges*lo*lo
            if floor > best[0]:
                continue
            if lo == hi:
                best = min(best,(floor,s,lo))
            else:
                mid = (lo+hi)//2
                todo.extend(((mid+1,hi),(lo,mid)))
    return best


def last_tie(x, y):
    """Only a tied core can support a tied border. Test those in reverse."""
    f, z = x.value, y.value
    if len(f) != N+1 or len(z) != N+1 or any(
            not (z[i-1] <= z[i] <= f[i] and f[i-1] <= f[i]) for i in range(1, N+1)):
        raise ArithmeticError("nonmonotone or missing core")
    tied = [i for i in range(1, N+1) if f[i] == z[i]]
    p = density(f, N)
    q = density(z, N)
    probes = 0
    for n in range(min(N, 8*tied[-1]//7), 0, -1):
        # Tied cores in the admissible interval. For every such s even
        # the cheapest possible reference rim must compete with z[n].
        lo = bisect_left(tied, (7*n+7)//8)
        hi = bisect_right(tied, n)
        if all(SCALE*(z[n]-f[s]) < (n*n+n*s+s*s)*p[n-s]
               for s in (tied[j] for j in range(hi-1, lo-1, -1))):
            continue
        probes += 1
        a, b = boxed(x,p,n)[0], boxed(y,q,n)[0]
        if a == b:
            return n, tied[-1], probes
        if a < b:
            raise ArithmeticError("lost reference border")
    raise ArithmeticError("no unit tie")


def standalone():
    plans = {}
    for name in NAMES:
        plans[name] = tables(N, plans.get("real"), name == "encoded", closing=True)
    return endpoints(plans)


WINDOWS = ((2022,2064), (3698,4654), (8162,8248), (16135,16504),
           (32264,33024), (60490,65536))


def check_windows(independent, control, revised):
    """One percent in both fields at every integer, plus adjacent failures."""
    if DEN != 10000:
        raise ArithmeticError("basis point scale changed")
    data = []
    for f,x,y in zip(independent, control, revised, strict=True):
        if any(not (v <= u <= h and (v < u or u == h))
               for h,u,v in zip(f.value, x.value, y.value, strict=True)):
            raise ArithmeticError("original grid tied strictly below standalone")
        data.append((f, density(f.value,N), y, density(y.value,N)))

    def both(n):
        for f,p,y,q in data:
            if covers(n, f.value, y.value, p, 100):
                continue
            if 100*boxed(y,q,n)[0] > 99*boxed(f,p,n)[0]:
                return False
        return True

    for j,(lo,hi) in enumerate(WINDOWS, 11):
        if not lo <= 2**j <= hi <= N or both(lo-1) or (hi < N and both(hi+1)):
            raise ArithmeticError(("window boundary",lo,hi))
        for n in range(lo,hi+1):
            if not both(n):
                raise ArithmeticError(("one percent", n))
    print("One percent at", sum(hi-lo+1 for lo,hi in WINDOWS),
          "integer orders in both fields", file=sys.stderr)


def report(control, revised, independent):
    check_windows(independent, control, revised)
    with Path(__file__).with_name("aligned-costs.tsv").open() as fp:
        old = {(r["field"], int(r["order"])): r for r in csv.DictReader(fp, delimiter="\t")}
    out = StringIO()
    put = csv.writer(out, delimiter="\t", lineterminator="\n").writerow
    put(("field","order","no_grids","original_grids","revised_grids",
         "saved_vs_no_grids","saving_vs_no_grids","saved_vs_original","saving_vs_original",
         "standalone_core","standalone_tile","control_core","control_tile",
         "revised_core","revised_tile"))
    for field, x, y, f in zip(FIELDS,control,revised,independent,strict=True):
        last, core, probes = last_tie(x,y)
        first, raw, tests = last_tie(f,y)
        expected = (50448,58752) if field == "real" else (38100,38080)
        if (last,core) != expected or (first,raw) != expected:
            raise ArithmeticError("last tie changed")
        if any(a > b for a,b in zip(x.value, f.value, strict=True)):
            raise ArithmeticError("standalone undercut grid menu")
        print(field, "vs standalone last tie", first, "last core tie", raw,
              "exact probes", tests, file=sys.stderr)
        print(field, "last tie", last, "last core tie", core, "exact probes", probes,
              file=sys.stderr)
        rows, plain = {}, {}
        prices = [(t,density(t.value,N)) for t in (f,x,y)]
        orders = {k for s,k in old if s == field} | {last,last+1,core,core+1,
                                                      first,first+1,raw,raw+1}
        orders.update(range(128,N+1,128))
        for n in sorted(orders):
            bills = [boxed(t,p,n) for t,p in prices]
            (h,i,j),(a,s,b),(c,u,d) = bills
            if n in (last,last+1,core,core+1) or n % 4096 == 0:
                if any(rim_minimum(t,n)[0] != cost for (t,_),(cost,_,_) in
                       zip(prices,bills,strict=True)):
                    raise ArithmeticError(("rim disagreement", field,n))
            if (field,n) in old:
                row = old[field,n]
                if int(row["aligned"]) != c or a > int(row["reference"]):
                    raise ArithmeticError(("other comparison", field,n))
            if not (c <= a <= h and (n <= last or c < a) and (n <= first or c < h)):
                raise ArithmeticError(("price order", field,n))
            rows[n] = Fraction(a-c, a)
            plain[n] = Fraction(h-c, h)
            put((field,n,h,a,c,h-c,f"{(h-c)/h:.8%}",a-c,f"{float(rows[n]):.8%}",
                 i,j,s,b,u,d))
        wins = 458 if field == "real" else 448
        ties = {1024,13312,19456,25600}
        if field == "real":
            ties.update((33792,38912,50176))
        for gaps in (rows,plain):
            if (sum(gaps[i]>0 for i in range(128,N+1,128)) != wins or
                    {i for i in range(1024,N+1,1024) if not gaps[i]} != ties):
                raise ArithmeticError(("aligned counts", field))
        for gaps, floor in ((plain, 3237400 if field == "real" else 2298400),
                            (rows, 6115 if field == "real" else 462)):
            if min(gaps[i] for i in range(4096,N+1,4096)) < Fraction(floor,10**8):
                raise ArithmeticError(("aligned floor", field))
        for step, end in ((128,8192), (128,N), (1024,N), (4096,N)):
            gaps = [(rows[i],i) for i in range(step,end+1,step)]
            low, k = min(gaps)
            print(field, "step", step, "wins", sum(diff>0 for diff,_ in gaps),
                  "minimum", f"{float(low):.8%}", "at", k, file=sys.stderr)
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    data = report(build(N, True, closing=True, menu=aligned_maps.common_maps()),
                  build(N, True, closing=True, menu=aligned_maps), standalone())
    if args.report:
        print(data, end="")
    elif data != Path(__file__).with_name("grid-isolation.tsv").read_text():
        raise ArithmeticError("sample prices changed")
