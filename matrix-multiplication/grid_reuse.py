"""Matched grid comparison using the existing recursive and border searches."""
import csv
import sys
from collections import deque
from io import StringIO
from pathlib import Path

import cycle_prices
from eisenstein import exterior
from path_prices import tables
from weighted_cover import Prices, rim_minimum
import reuse_catalog

NAMES = ("real", "cartesian", "encoded")
FIELDS = ("real", "complex")


def build(n, shared, *, closing=False, menu=None, gauge=False, plans=None):
    if menu is None and shared:
        menu = reuse_catalog
    tables_by_mode, core = {}, {}
    for i, name in enumerate(NAMES):
        t = tables(n, tables_by_mode.get("real"), i == 2, shared=shared, closing=closing,
                   gauge=gauge)
        tables_by_mode[name] = t
        f = t[0].value
        real = tables_by_mode["real"][0].value
        a,z = cycle_prices.sweep(n, i, f, real, menu=menu)
        for k in range(1,n+1):
            z[k] = min(z[k], a[k])
        cycle_prices.recurse(z, i, core["real"].value if i else None, menu=menu)
        if any(not 0 < z[k] <= f[k] for k in range(1,n+1)):
            raise ArithmeticError("lost standalone option")
        core[name] = Prices(t[0].width,z,None)
        print(name, "revised" if shared else "reference", n, file=sys.stderr, flush=True)
    if plans is not None:
        plans.update(tables_by_mode)
    return core["real"], exterior(core["cartesian"], core["encoded"])


N = 65536
BILLION = 10**9
CEILINGS = (1024, 2048, 4096, 8192, 16384, 32768, N)
FLOORS = {
    "real": (1835494, 392664, 214980, 119952, 14528, 8194, 3976),
    "complex": (1402865, 265920, 144493, 82224, 9631, 5245, 2708),
}
EXTRA = (147,148,495,496,1545,1547,5377,5888,10000,12288,15513,16384,
         21504,24576,32768,40960,49152,59319,65536)


def verify(field, a, b):
    """Every eligible core keeps the reference border. Exact for small orders."""
    start = 496 if field == "real" else 148
    f, z = a.value, b.value
    if len(f) != N+1 or len(z) != N+1:
        raise ArithmeticError("short price table")
    queue = deque()
    low = BILLION,0
    for n in range(1, N+1):
        g = f[n]-z[n]
        if g < 0 or f[n-1] > f[n] or z[n-1] > z[n]:
            raise ArithmeticError(("monotonicity", field, n))
        while queue and queue[-1][0] >= g:
            queue.pop()
        queue.append((g,n))
        while 8*queue[0][1] < 7*n:
            queue.popleft()
        if n < start-1:
            continue
        if n <= 1024:
            x,y = rim_minimum(a,n)[0], rim_minimum(b,n)[0]
            if n == start-1:
                if x != y:
                    raise ArithmeticError(("preceding tie", field, n))
                continue
            floor = BILLION*(x-y)//x
        else:
            floor = BILLION*queue[0][0]//f[n]
        if floor <= 0:
            raise ArithmeticError(("finite margin", field, n))
        low = min(low,(floor,n))
        if n in CEILINGS:
            if low[0] != FLOORS[field][CEILINGS.index(n)]:
                raise ArithmeticError(("changed margin", field, n, low))
            print(field, "through", n, "guaranteed ppb", low[0], "bound at", low[1],
                  file=sys.stderr)


def report(reference, candidate):
    out = StringIO()
    write = csv.writer(out, delimiter="\t", lineterminator="\n").writerow
    write(("field","order","matched_grids","revised_grids","saved","saving",
           "reference_core","reference_tile","revised_core","revised_tile"))
    with Path(__file__).with_name("path-grid-control.tsv").open() as stream:
        control = {(r["field"],int(r["order"])):int(r["independent_with_grids"])
                   for r in csv.DictReader(stream, delimiter="\t")}
    for field,a,b in zip(FIELDS, reference, candidate, strict=True):
        verify(field, a, b)
        wins = 0
        for n in sorted(set(range(128,8193,128)).union(EXTRA)):
            x,s,h = rim_minimum(a,n)
            y,u,k = rim_minimum(b,n)
            if (field,n) in control:
                if control[field,n] != x:
                    raise ArithmeticError(("reference changed", field, n))
                wins += y < x
            write((field,n,x,y,x-y,f"{(x-y)/x:.8%}",s,h,u,k))
        if wins != (62 if field == "real" else 63):
            raise ArithmeticError(("changed sample count", field, wins))
        print(field, wins, "wins in 64 matched samples", file=sys.stderr)
    return out.getvalue()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true")
    options = parser.parse_args()
    data = report(build(N, False), build(N, True))
    if options.report:
        print(data, end="")
    elif data != Path(__file__).with_name("grid-reuse.tsv").read_text():
        raise ArithmeticError("matched sample prices differ")
