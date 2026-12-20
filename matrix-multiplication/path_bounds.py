"""Finite order certificates and the induction for shared linear maps.

Run from this directory with Python 3.11 or later, standard library only.
The default run verifies the bounds and checks path-samples.tsv.
"""
import csv
from collections import deque
from pathlib import Path
from io import StringIO

from batch_only import DEN, covers, density
from path_prices import bill, build, endpoints, expand, steps
from section_total import ceil
from weighted_cover import Prices, rim_minimum

N = 98304
M = 7425
SMALL = 8192
PATH = {1: ((496, 10), (991, 25), (4753, 40), (7426, 50), (7429, 100)),
        2: ((148, 10), (496, 25), (2377, 40), (3970, 50), (5154, 100))}
GRID = {1: ((3334, 50), (5959, 100)), 2: ((3334, 50), (3688, 100))}
FIELDS = ("real", "complex")


def induction(plain, joint):
    """90 bp of the enlarged core bill. Check all short children directly."""
    rates = steps()
    # If the first branch falls short, try independent square steps at
    # the same padded size. Their order here affects only checking time.
    alternatives = sorted(rates, key=lambda x: 10**12*x[1]**120//x[0]**331)
    if not (max(d for d, *_ in rates) == 1024 and len(rates) == 179 and
            7*N//8 >= 84*1024 and N >= 6*M and 53*21 >= 104 and
            3*53 >= 2*53+5 and (2, 7, 15) in [row[:3] for row in rates]):
        raise ArithmeticError("induction constants")
    for name in plain:
        f, w = plain[name][0].value, plain[name][0].width
        z, t = joint[name][0].value, joint[name][1].value
        if len(f) != N+1 or len(t) < M:
            raise ArithmeticError("insufficient induction window")
        for s in range(84, N+1):
            if 5*f[min(N, 8*s//7+1)] > 9*f[s]:
                raise ArithmeticError(("growth", name, s))
        low = min((10**6*(f[n]-z[n])//(f[n]+53*w*n*n), n) for n in range(M, N+1))
        if low[0] < 9000:
            raise ArithmeticError(("starting margin", name, low))
        count = switched = 0
        for d, r, a, e, q, rebate in rates:
            for v in range(N//d+1, M):
                n = d*v
                ref = r*f[v]+w*a*v*v
                limit = DEN*ref-90*(ref+53*w*n*n)
                work = r*z[v]+w*a*v*v+min(0, e*q*(t[v]-4*z[v])-w*rebate*v*v)
                count += 1
                if DEN*work <= limit:
                    continue
                switched += 1
                for b, rank, linear, *_ in alternatives:
                    h = ceil(n, b)
                    if h <= N and DEN*(rank*z[h]+w*linear*h*h) <= limit:
                        break
                else:
                    raise ArithmeticError(("short child", name, d, v))
        print(name, "minimum core ppm and side", low, "short children", count,
              "alternative branches", switched, flush=True)


def with_grids(joint):
    """Feasible small-order grid plans. Use shared children at the points."""
    from cycle_prices import sweep, recurse
    data = {}
    real = joint["real"][0].value[:SMALL+1]
    for mode, name in enumerate(("real", "cartesian", "encoded")):
        f = joint[name][0].value[:SMALL+1]
        a, z = sweep(SMALL, mode, f, real)
        for i in range(1, SMALL+1):
            z[i] = min(z[i], a[i])
        recurse(z, mode, data["real"][0].value if mode else None)
        if any(not 0 < z[i] <= f[i] for i in range(1, SMALL+1)):
            raise ArithmeticError("lost path option")
        data[name] = [Prices(1+(mode != 0), z, None)]
    return endpoints(data)


def finite(reference, candidate, bands, multiple=False):
    """Screen all reference cores, bisect if needed, then price rims exactly."""
    f, z, w = reference.value, candidate.value, candidate.width
    end = len(z)-1
    if len(f) < len(z) or any(f[n-1] > f[n] or z[n-1] > z[n] or z[n] > f[n]
                               for n in range(1, end+1)):
        raise ArithmeticError("price order")
    p = density(f, end)
    queue = deque()
    exact = 0
    # For a claim at a given n, rim tiles never have side > n.
    for n in range(1, end+1):
        gap = f[n]-z[n]
        while queue and queue[-1][0] >= gap:
            queue.pop()
        queue.append((gap, n))
        while 8*queue[0][1] < 7*n:
            queue.popleft()
        target = max((bp for start, bp in bands if n >= start), default=0)
        if multiple and n >= 384 and n % 128 == 0:
            target = max(target, 25)
        if DEN*queue[0][0] >= target*f[n] or covers(n, f, z, p, target):
            continue
        before = rim_minimum(reference, n)[0]
        after = rim_minimum(candidate, n)[0]
        if DEN*(before-after) < target*before:
            raise ArithmeticError(("rim", w, n, target, before, after))
        exact += 1
    for start, bp in bands:
        n = start-1
        before = rim_minimum(reference, n)[0]
        after = rim_minimum(candidate, n)[0]
        if (DEN*(before-after) >= bp*before or
                (bp == 10 and before != after)):
            raise ArithmeticError(("preceding order", n, bp))
    print(FIELDS[w-1], "through", end, bands, "exact fallbacks", exact, flush=True)


ORDERS = (128, 147, 148, 160, 224, 227, 228, 256, 384, 495, 496, 512,
          768, 990, 991, 1024, 1536, 1664, 1920, 2048, 2176, 2432, 2816,
          2944, 3072, 3328, 3333, 3334, 3456, 3685, 3687, 3688, 3969, 3970,
          4096, 5153, 5154, 5958, 5959, 6144, 7425, 7426, 7428, 7429,
          8192, 10000, 12288, 15513, 16384, 24576, 32768, 49152, 65536)


def samples(old, plain, joint, grid):
    """Expand both path-free and path-enabled plans. Include prior grid offers."""
    previous = Path(__file__).with_name("cycle-samples.tsv")
    with previous.open() as stream:
        known = {(row["field"], int(row["order"])): row
                 for row in csv.DictReader(stream, delimiter="\t")}
    out = StringIO()
    write = csv.writer(out, delimiter="\t", lineterminator="\n").writerow
    write(("field", "order", "previous_reference", "matched_reference",
           "paths", "matched_real_products", "path_real_products", "path_core",
           "path_tile", "path_saving", "small_grid_menu", "previous_grid_menu",
           "best_available", "saving_vs_matched"))
    for name, a, b, c, g in zip(FIELDS, endpoints(old), endpoints(plain),
                               endpoints(joint), grid, strict=True):
        for n in ORDERS:
            prior = rim_minimum(a, n)[0]
            ref, plan = rim_minimum(b, n), rim_minimum(c, n)
            x, y = ref[0], plan[0]
            left = bill(plain, name, n, ref)
            right = bill(joint, name, n, plan)
            small = rim_minimum(g, n)[0] if n <= SMALL else None
            row = known.get((name, n))
            if row and int(row["unbatched"]) != prior:
                raise ArithmeticError(("prior reference", name, n))
            legacy = int(row["with_cycle"]) if row else None
            best = min(t for t in (small, legacy, y) if t is not None)
            if not 0 < best <= y <= x <= prior:
                raise ArithmeticError("invalid order of prices")
            if n >= 2048 and n & (n-1) == 0 and DEN*(x-best) < 350*x:
                raise ArithmeticError(("power of two", name, n))
            write((name, n, prior, x, y, left, right, *plan[1:], f"{(x-y)/x:.6%}",
                   small, legacy, best, f"{(x-best)/x:.6%}"))
    return out.getvalue()


def verify(old, plain, joint, report):
    import path_tail
    induction(plain, joint)
    path_tail.verify(plain)
    for name in plain:
        for t in (plain, joint):
            for k, tab in enumerate(t[name]):
                for n in range(1, len(tab.value)):
                    expand(t, name, n, k)
    print("All selected core plans expanded into costs and real products", flush=True)
    reference = endpoints(plain)
    for b, c in zip(reference, endpoints(joint), strict=True):
        finite(b, c, PATH[b.width], True)
    grid = with_grids(joint)
    for b, g in zip(reference, grid, strict=True):
        finite(b, g, GRID[b.width])
    data = samples(old, plain, joint, grid)
    if report:
        print(data, end="")
    elif Path(__file__).with_name("path-samples.tsv").read_text() != data:
        raise ArithmeticError("sample report mismatch")
    else:
        print("All sample counts match")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="print the TSV after the checks")
    options = parser.parse_args()
    verify(*build(N), options.report)
