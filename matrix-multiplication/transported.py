"""Transport changes on the small tensor factors outside the large base.

The order-two construction uses one addition per external basis and twelve
internal additions including output transposition. See transported.md.
"""
from array import array
from functools import cache
from itertools import product

from transported_maps import savings
from weighted_cover import Prices, menu, build, rim_minimum
from weighted_lita import Tape

DEPTH = 4
START = 700
STOP = 64*(START-1)
MAX = 65536


def factor(slot, tape):
    """Return the four external wires and seven internal output wires."""
    add = tape.add
    a, b, c, d = range(1, 5)
    if slot == 0:
        s = add(c, d)
        core = a, b, d, s
        u = add(s, -a)
        return core, (a, b, add(b, -u), d, s, u, add(d, -u))
    if slot == 1:
        s = add(b, -a)
        core = a, c, d, s
        u = add(d, -s)
        return core, (a, c, d, add(u, -c), s, u, add(u, -a))
    s = add(b, d)
    core = a, b, c, s
    u = add(s, c)
    return core, (add(a, u), a, b, -c, s, u, add(u, -b))


def coefficients():
    """Check all trilinear coefficients and the three splits of the addition tapes."""
    cols = []
    for slot in range(3):
        tape = Tape(4)
        ext, tape.outputs = factor(slot, tape)
        if (len(tape.gates) != 4 or tape.scales or set(map(abs, ext)) !=
                {1, 2, 3, 4, 5}-{(3, 2, 4)[slot]}):
            raise ArithmeticError("wrong factor change")
        available = set(ext)
        for j, (x, y, _) in enumerate(tape.gates[1:], 6):
            if abs(x) not in available or abs(y) not in available:
                raise ArithmeticError("missing external coordinate")
            available.add(j)
        if not available.issuperset(map(abs, tape.outputs)):
            raise ArithmeticError("internal map uses standard inputs")
        cols.append([tape.apply([int(i == k) for i in range(4)]) for k in range(4)])
    for x, y, z in product(range(4), repeat=3):
        expected = int(x//2 == z//2 and x%2 == y//2 and y%2 == z%2)
        if sum(a*b*c for a,b,c in zip(cols[0][x], cols[1][y], cols[2][z])) != expected:
            raise ArithmeticError("incorrect order-two coefficient")
    print("All 64 tensor coefficients and three factor changes verified")


@cache
def options(shift=True, depth=DEPTH, *, four=None):
    """Generate the square steps. A width may have competing ranks and prices."""
    if depth not in range(DEPTH+1):
        raise ValueError("unknown depth")
    out = []
    for d, r, a in [(1,1,0), *menu("moved")]:
        if d == 4 and four is not None:
            a = four
        if shift and d >= 10:
            a -= savings(d)
        for j in range(depth+1):
            width = d*2**j
            if width == 1:
                continue
            rank = r*7**j
            maps = a*4**j+4*r*(7**j-4**j)+3*j*d*d*4**j//4
            if not (rank >= width**2 and 0 <= maps <= 53*(rank-width**2)):
                raise ArithmeticError("map allowance")
            out.append((width, rank, maps, d, j))
    return tuple(out)


def prices(limit, shift=True, depth=DEPTH, real=None, encoded=False, *, four=None):
    """Exact minimum including the rectangular branch at every square level."""
    if encoded and real is None:
        raise ValueError("encoded complex inputs require a real table")
    w = 1 if real is None else 2
    opts = options(shift, depth, four=four)
    rates = [(d,r,w*a,s) for s,(d,r,a,_,_) in enumerate(opts, 2)]
    f, path = array("Q", [0]), array("h", [0])
    for n in range(1, limit+1):
        best, code = w*(2*w*n-1)*n*n, 0
        if real is not None:
            converted = 3*real.value[n]+(4 if encoded else 5)*n*n
            if encoded or converted < best:
                best, code = converted, 1
        if n > 1:
            for d, r, a, s in rates:
                m = (n-1)//d+1
                v = r*f[m]+a*m*m
                if v < best:
                    best, code = v, s
            x, y, h = (n+2)//3, (n+1)//2, (n+5)//6
            hk = 15*(f[x]+4*f[h])+w*(34*x*y+36*x*x)
            if hk < best:
                best, code = hk, -1
        if best < f[-1]:
            raise ArithmeticError("nonmonotone price")
        f.append(best)
        path.append(code)
    return Prices(w, f, path)


def describe(table, n, shift=True, depth=DEPTH):
    step = table.path[n]
    if step < 2:
        return table.prefix(n)
    _, _, _, d, j = options(shift, depth)[step-2]
    return f"{d}*2^{j}" if j else str(d)


def real_bounds(ref, new):
    """Prove the 1% and 31/20 margins on their respective induction windows."""
    f, z = ref.value, new.value
    if not all(a <= 53*(r-d*d) for d,r,a in menu("moved")):
        raise ArithmeticError("real allowance")
    # For x=floor(8s/7)+1 all ceil children preserve 7x <= 8s+7.
    if 20*(8*START+7)**2 > 31*(7*START)**2:
        raise ArithmeticError("area growth")
    low = min(((f[n]-z[n])*10**6//(f[n]+53*n*n), n) for n in range(START, STOP+1))
    high = max(((f[8*n//7+1]*10**6+f[n]-1)//f[n], n) for n in range(START, STOP+1))
    if low[0] < 10000 or high[0] > 1550000:
        raise ArithmeticError("paired margin")
    print("Real induction, minimum ppm and maximum growth in millionths", low, high)


if __name__ == "__main__":
    import sys
    coefficients()
    orders = tuple(map(int, sys.argv[1:])) or (128, 256, 512, 1024, 2048, 3072,
            4096, 4608, 6144, 8192, 16384, 32768, 65536)
    if not all(1 <= n <= MAX for n in orders):
        raise ValueError("order outside report table")
    reference = build("moved", "real", MAX)
    transported = prices(MAX, False)
    shifted = prices(MAX)
    real_bounds(reference, shifted)
    for n in orders:
        old, mid, new = [rim_minimum(x, n) for x in (reference, transported, shifted)]
        print(n, old[0], mid[0], new[0], f"{1-new[0]/old[0]:.4%}",
              f"{1-new[0]/mid[0]:.4%}", describe(shifted,new[1]), *new[1:])
