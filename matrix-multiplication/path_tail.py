"""Reprice the saved batch-only grids against shorter standalone maps.

verify(plain) consumes the standalone tables from path_prices.build(N).
The old 32-entry point tables only authenticate the archived TSV charges.
The proof uses the new prices, including on the grid's outer square step.
"""
from csv import DictReader
from math import isqrt
from pathlib import Path

from batch_only import BASES
from four_maps import REWEIGHTED
from live_fibres import compact
from path_prices import steps
from transported import prices


N = 98_304
RANK = 14_180
FLOOR = {1: 448, 2: 655}  # hundredths per real component
# Closed bands. The final one spans a factor of 32 for subsequent LITA layers.
BANDS = ((N, 131_072, 3, 5), (131_072, 262_144, 6, 8),
         (262_144, 32*262_144, 8, 11))


def induction():
    """Certify the standalone lower floor and the cost of the outer layers."""
    if not (32**913 < RANK**331 and RANK**120 < 32**331 and
            11*331 < 4*913 and 25*331 < 69*120):
        raise ArithmeticError("exponent bounds")
    bases = {d: (r, a) for d, r, a, _, q, _ in steps() if q == 1}
    if len(steps()) != 179 or bases[32] != (RANK, 105_311):
        raise ArithmeticError("shortened square menu")
    for d, r, a, _, _, _ in steps():
        if (d, r) == (32, RANK):
            if not 8*(r-d*d) <= a <= 9*(r-d*d):
                raise ArithmeticError("LITA-32 extension price")
            continue
        # For n>N, ceil(n/d)^(omega-2) exceeds floor(m^(3/4)).
        m = N//d + 1
        scale = FLOOR[1]*isqrt(isqrt(m**3))
        lhs = scale*r - 100*max(0, 8*(r-d*d) - a)
        if lhs <= 0 or lhs**120 < scale**120*d**331:
            raise ArithmeticError(("square deficit", d, r))

    # Classical stopping, the rectangular split, 3M, and decreasing
    # cost per unit volume from side 16, as in batch-only.md.
    real, both = FLOOR[1], FLOOR[2]
    power = isqrt(isqrt(N**3))
    if not (0 < real < both and both**5 < N*100**5 and
            3**331 < 21**120 and 6**331 < 141**120 and
            150*(141+4*21) > 11*21*141 and
            100*(N+2) <= 108*N and 100*(N+5) <= 108*N and
            15*8*(36**2+4*18**2) < 32*100**2 and
            real*power > 10*100*24 and (3*real-2*both)*power >= 8*100 and
            real*6*8 > 8*100*25):
        raise ArithmeticError("other induction constants")
    return bases


def lower(w, f, g):
    """Check both internal coordinate prices, before exterior conversion."""
    if min(len(f), len(g)) <= N:
        raise ValueError("standalone tables must include order 98304")
    scale = (w*FLOOR[w])**120
    for n in range(1, N+1):
        bound = min(f[n], g[n])
        if bound <= 0 or (100*(bound+8*w*n*n))**120 < scale*n**331:
            raise ArithmeticError(("finite power floor", w, n))
        if n < 16 and bound < w*n**3:
            raise ArithmeticError(("small volume floor", w, n))


def witnesses(plain, bases):
    """Read each saved interval once. The old operations are never a bound."""
    old_bases = {d: (r, a) for d, r, a, _, j in BASES if not j}
    real = prices(32, four=REWEIGHTED)
    old = {"real": real, "cartesian": prices(32, real=real, four=REWEIGHTED),
           "encoded": prices(32, real=real, encoded=True, four=REWEIGHTED)}
    end = {1: N, 2: N}
    counts = {1: 0, 2: 0}
    with Path(__file__).with_name("batch-only.tsv").open(newline="") as file:
        for row in DictReader(file, delimiter="\t"):
            w = {"real": 1, "complex": 2}[row["field"]]
            a, b = int(row["lower"]), int(row["upper"])
            if b <= N:
                continue
            if not end[w] == a < b:
                raise ArithmeticError(("interval coverage", w, end[w], a, b))
            band = next((v for v in BANDS if v[0] <= a < b <= v[1]), None)
            if band is None:
                raise ArithmeticError(("interval crosses band", w, a, b))
            percent = band[w+1]
            s, d, t, k = (int(row[key]) for key in
                          ("padded_side", "outer_base", "digit_length", "point_side"))
            grid = row["grid"]
            method = grid if grid == "centered" else int(grid)
            encoded = {"True": True, "False": False}[row["encoded"]]
            name = "encoded" if encoded else ("real" if w == 1 else "cartesian")
            v = t**3*k
            if not (s == d*v and s >= b and 6 <= t <= 24 and 1 <= k <= 32
                    and method in (12, 14, 23, 24, "centered")
                    and (not encoded or w == 2)):
                raise ArithmeticError(("invalid grid", w, a))
            p, points, linear = compact(method, t)
            rank, maps = bases[d]
            old_rank, old_maps = old_bases[d]
            groups = (rank+p-1)//p

            def cost(point, outer):
                return (groups*(points*point+w*linear*k*k) + w*outer*v*v
                        + (9*s*s if encoded else 0))

            if (rank != old_rank or int(row["basis_points"]) != 100*(percent+1)
                    or cost(old[name].value[k], old_maps) != int(row["operations"])):
                raise ArithmeticError(("archived grid price", w, a))
            work = cost(plain[name][0].value[k], maps)
            # (work+9ws²) <= (1-percent/100) w lambda_w a^(913/331).
            if (10_000*(work+9*w*s*s))**331 > ((100-percent)*w*FLOOR[w])**331*a**913:
                raise ArithmeticError(("repriced grid bound", w, a, percent))
            counts[w] += 1
            end[w] = b
    if not end[1] == end[2] == BANDS[-1][1] == 32*BANDS[-1][0]:
        raise ArithmeticError("missing terminal band")
    return counts


def verify(plain):
    """Check the lower bound and both continuous covers from N to infinity."""
    bases = induction()
    f = plain["real"][0].value
    lower(1, f, f)
    lower(2, plain["cartesian"][0].value, plain["encoded"][0].value)
    counts = witnesses(plain, bases)
    print("Repriced grids from", N, "real/complex intervals", counts[1], counts[2])
    return counts
