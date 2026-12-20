"""Isolate batching with all map and basis improvements on both sides.

Only integer arithmetic is used for guarantees. No dense matrix is built.
"""
from broad_prices import MAX, METHODS, envelope, tail
from transported import options
from four_maps import REWEIGHTED
from live_fibres import compact, revised
from section_total import ceil
from weighted_cover import rim_minimum

DEN = 10000
SCALE = 10**6
SAMPLES = (2048, 3072, 4096, 6144, 8192, 12288, 16384, 21504, 24576, 32768,
           40960, 49152, 59319, 65536)


# Lower endpoints and guaranteed basis points. The last increase in each
# finite range is maintained until the large-order certificate takes over.
FINITE = {1: ((50431, 1), (58796, 100)),
          2: ((32263, 1), (38644, 100), (38669, 200), (50439, 400))}
TAIL = {1: ((MAX, 98304, 100), (98304, 2*MAX, 400), (2*MAX, 4*MAX, 700),
            (4*MAX, 128*MAX, 900)),
        2: ((MAX, 98304, 400), (98304, 2*MAX, 600), (2*MAX, 4*MAX, 900),
            (4*MAX, 128*MAX, 1200))}


BASES = options(True, 4, four=REWEIGHTED)
FLOOR = {1: 450, 2: 657}  # hundredths per component
RANK = 14180
LINEAR = 109182


def induction():
    """Check the coefficients for all terms in the reference lower bound."""
    if not (MAX == 65536 and 32**913 < RANK**331 and RANK**120 < 32**331 and
            len(BASES) == 179 and max(row[0] for row in BASES) == 1024 and
            8*(RANK-1024) <= LINEAR <= 9*(RANK-1024)):
        raise ArithmeticError("order-32 or exponent constants")
    for d, r, a, _, _ in BASES:
        if (d, r) == (32, RANK):
            if a != LINEAR:
                raise ArithmeticError("order-32 map cost")
        else:
            lhs = 16*FLOOR[1]*r-100*max(0, 8*(r-d*d)-a)
            if lhs <= 0 or lhs**120 < (16*FLOOR[1])**120*d**331:
                raise ArithmeticError(f"square deficit at {(d,r)}")
    if not (3**331 < 21**120 and 6**331 < 141**120 and
            150*(141+4*21) > 11*21*141 and FLOOR[1] < FLOOR[2] and
            3*FLOOR[1]-2*FLOOR[2] >= 30 and
            FLOOR[1]*6*8 > 800*25 and FLOOR[2]**5 < MAX*100**5):
        raise ArithmeticError("other induction constants")


def lower(w, f, e):
    """Test both coordinate systems, before any external conversion cost."""
    scale = (w*FLOOR[w])**120
    for n in range(1, MAX+1):
        bound = min(f[n], e[n])
        if (100*(bound+8*w*n*n))**120 < scale*n**331:
            raise ArithmeticError(f"power floor at {n}")
        if n < 16 and bound < w*n**3:
            raise ArithmeticError("small cube density")


def frontier(w, f, e):
    """Feasible square batches. The grids include a zero-filled final group."""
    best = {}
    for method in METHODS:
        for t in range(6, 25):
            q = t**3
            p, r, a = compact(method, t)
            for d, rank, maps, _, j in BASES:
                if j or rank+1 < p:
                    continue
                groups = ceil(rank, p)
                for k in range(1, 33):
                    v = q*k
                    n = d*v
                    if n < MAX:
                        continue
                    if n > 36*4*MAX:
                        break
                    def price(one):
                        return groups*(r*one+w*a*k*k)+w*maps*v*v
                    bill = price(f[k])
                    encoded = False
                    if w == 2 and price(e[k])+9*n*n < bill:
                        bill = price(e[k])+9*n*n
                        encoded = True
                    charge = bill+9*w*n*n
                    if n not in best or best[n][0] > charge:
                        best[n] = (charge, d, method, t, k, encoded)
    result = []
    for s in sorted(best, reverse=True):
        if not result or best[s][0] < result[-1][1]:
            result.append((s, *best[s]))
    return result[::-1]


def intervals(w, f, e):
    """Each record certifies a closed interval of real orders, including endpoints."""
    steps = frontier(w, f, e)
    proof = []
    bands = TAIL[w]
    if bands[0][0] != MAX or bands[-1][1] != 32*bands[-1][0]:
        raise ArithmeticError("missing scale range")
    end = MAX
    for lo, hi, bp in bands:
        if lo != end or lo >= hi:
            raise ArithmeticError("incomplete band")
        a = lo
        i = 0
        scale = ((DEN-bp)*w*FLOOR[w])**331
        while a < hi:
            bound = scale*a**913
            while i < len(steps) and (DEN*100*steps[i][1])**331 <= bound:
                i += 1
            if not i or steps[i-1][0] <= a:
                raise ArithmeticError(f"uncovered order at {(w,a,bp)}")
            s, charge, *plan = steps[i-1]
            end = min(s, hi)
            proof.append((a, end, bp, s, charge-9*w*s*s, *plan))
            a = end
    return proof


def witness(w, n, proof):
    """Return a padded schedule at any requested order in the infinite range."""
    if n < MAX:
        raise ValueError(f"plan lookup starts at {MAX}")
    scale = 1
    while n > proof[-1][1]*scale:
        scale *= 32
    a, b, bp, s, work, *plan = next(row for row in reversed(proof)
                                    if row[0]*scale <= n <= row[1]*scale)
    m = s
    while m < scale*s:
        work = RANK*work+LINEAR*w*m*m
        m *= 32
    if m < n:
        raise ArithmeticError("short schedule")
    return work, scale, s, plan, bp


def density(f, limit=MAX):
    """Lower cost per unit long-side area at thickness h, scaled by SCALE."""
    p = [0]*(limit+1)
    low = SCALE*f[1]
    for b in range(1, limit+1):
        low = min(low, SCALE*f[b]//b**3)
        p[b] = low*b
    high = SCALE*f[limit]
    for b in range(limit, 0, -1):
        high = min(high, SCALE*f[b]//(b*b))
        p[b] = min(p[b], high)
        if b < limit:
            p[b] = min(p[b], p[b+1])
    return p


def covers(n, f, c, p, bp, *, feasible=None):
    """Keep the same rim or use a feasible whole-order bill, by default c[n]."""
    target = bp*f[n]
    whole = SCALE*DEN*(c[n] if feasible is None else feasible)
    stack = [(ceil(7*n, 8), n)]
    while stack:
        a, b = stack.pop()
        if DEN*(f[a]-c[b]) >= target:
            continue
        if whole <= (DEN-bp)*(SCALE*f[a]+(n*n+n*a+a*a)*p[n-b]):
            continue
        if a == b:
            return False
        m = (a+b)//2
        stack.append((a, m))
        stack.append((m+1, b))
    return True


def compare(field, plans, emit, report):
    table, core, normal, encoded = envelope(MAX, 4, True, field, four=REWEIGHTED,
                                            maps=(compact, revised))
    f = table.value
    if any(not (0 < core[s] <= f[s] and f[s-1] <= f[s] and core[s-1] <= core[s])
           for s in range(1, MAX+1)):
        raise ArithmeticError("nonmonotone price")
    p = density(f)
    w = table.width
    direct = normal.f
    alt = encoded.f if w == 2 else direct
    lower(w, direct, alt)
    proof = intervals(w, direct, alt)
    print(field, len(proof), "closed intervals", flush=True)
    for a, b, bp, *_ in proof:
        if witness(w, a, proof)[-1] < bp or witness(w, b, proof)[-1] < bp:
            raise ArithmeticError("incorrect interval lookup")
    for n in plans:
        print(field, n, "cost, scale, core, [base, grid, digit, point, encoded], bp",
              witness(w, n, proof), flush=True)
    if emit:
        for row in proof:
            print(field, "interval", *row)
    for n in range(FINITE[w][0][0], MAX):
        bp = max(bp for start, bp in FINITE[w] if start <= n)
        if not covers(n, f, core, p, bp):
            raise ArithmeticError(f"finite cover at {(w,n,bp)}")
    levels = [x[1] for x in FINITE[w]]+[x[2] for x in TAIL[w]]
    if levels != sorted(levels):
        raise ArithmeticError("decreasing guarantee")
    print(field, "finite range verified", FINITE[w], flush=True)
    if report:
        for n in SAMPLES:
            old = rim_minimum(table, n)[0]
            new = rim_minimum(table, n, core)[0]
            print(field, n, old, new, f"{(old-new)/old:.6%}", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="print exact sample prices")
    parser.add_argument("--intervals", action="store_true", help="print all closed intervals")
    parser.add_argument("--plan", action="append", type=int, default=[],
                        help="give a certified bill and schedule for an order >= 65536")
    args = parser.parse_args()
    induction()
    tail(compact)
    for field in ("real", "converted"):
        compare(field, args.plan, args.intervals, args.report)
