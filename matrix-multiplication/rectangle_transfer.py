"""Transport two binary levels inside a rectangular grid point.

For i >= START and i <= j <= 2*i let T be broad_cover.rectangle_prices(i,j)
in any of its three modes and w its real width (1,2,2). The circuit below
saves at least (T + 5*w*i*j)/DEN. For a direct partial-lane point the
corresponding saving is at least (T + 5*w*i*j)/PARTIAL_DEN.

The point still has format (i,j,i). No grid, digit capacity or reference
price changes. Run with standard-library Python 3.11 or newer.
"""
from itertools import product
from math import comb

from broad_cover import rectangle_prices
from transported import factor
from weighted_lita import Tape

START = 137
DEN = 4000
PARTIAL_DEN = 64
WIDTH = (1, 2, 2)


def half(n):
    return (n+1)//2


def transport(i, j):
    """Use two levels with the external maps ahead of both internal maps.

    Pad to 4x by 4y by 4x. The forward maps have 4+4 external and
    3*(4+7) internal additions each. Transposition adds 49-16 to the
    test charge. Each of the 49 grandchildren keeps its reference price.
    """
    x, y = half(half(i)), half(half(j))
    maps = 82*x*y+74*x*x
    return tuple(49*c+w*maps for c,w in zip(rectangle_prices(x,y), WIDTH))


def convert(real, i, j, mode):
    return 3*real+2*i*j+(4-mode)*i*i


def improved(i, j):
    """Base band allows transport above or below the conversion to real.

    After the band use an ordinary binary split or three real products.
    Keeping the unaltered reference is always legal.
    """
    if i < START or not i <= j <= 2*i:
        raise ValueError("outside the rectangular transfer cone")
    m, l = half(i), half(j)
    a = 8*m*l+7*m*m
    if m < START:
        best = list(transport(i, j))
        real = transport(m, l)[0]
        for mode in (1, 2):
            best[mode] = min(best[mode], 7*convert(real, m, l, mode)+2*a)
    else:
        best = [7*c+w*a for c,w in zip(improved(m, l), WIDTH)]
    best[0] = min(best[0], rectangle_prices(i, j)[0])
    for mode in (1, 2):
        best[mode] = min(best[mode], convert(best[0], i, j, mode),
                         rectangle_prices(i, j)[mode])
    return tuple(best)


def partial(i, j):
    """Replace one direct real product by a binary split at full padding.

    Partial lanes use one or three such products with unchanged conversions.
    A short lane replaces j by j-1 before calling this function.
    """
    m, l = half(i), half(j)
    return (2*j-1)*i*i, (14*m+8)*m*l


def margins(a, b, u, v):
    """All i>=START, j>=i, written on four parity classes with u,v>=0."""
    m = half(START+a)+u
    l = m+int(b > a)+v
    i, j = 2*m-a, 2*l-b
    before, after = partial(i, j)
    saving = before-after
    # Mode 1 has the more expensive of the two three-real-product maps.
    cart = convert(before, i, j, 1)
    return (
        8*saving-i**3,                    # classical real loses strictly
        (8*j-2)*i*i-cart-1,               # Cartesian classical loses too
        PARTIAL_DEN*saving-before-5*i*j,
        3*PARTIAL_DEN*saving-cart-10*i*j,
        7*5*m*l-(8*m*l+7*m*m)-5*i*j,      # one binary level per component
        3*5*i*j-convert(0, i, j, 1)-10*i*j,
    )


def induction():
    """Certify the six polynomial inequalities by integer forward differences.

    Above the initial band, START <= m <= l <= 2m. The last two inequalities
    let the child allowances pay for a binary level or for a conversion at
    the same side after the real case. For partial lanes at grid side n,
    i=ceil(n/(3Q)), j=ceil(n/(2Q)). Then j>3(i-1)/2>=i and j<=2i, so
    both j and j-1 satisfy the point hypotheses.
    """
    if START < 3:
        raise ArithmeticError("short lane")
    # The margins are at most cubic in each variable. Their mixed forward
    # differences at (0,0) multiply nonnegative binom(u,r) binom(v,s).
    for a,b in product(range(2), repeat=2):
        values = {(u,v): margins(a,b,u,v) for u,v in product(range(4), repeat=2)}
        for r,s in product(range(4), repeat=2):
            for k in range(len(values[0,0])):
                delta = sum((-1)**(r+s-u-v)*comb(r,u)*comb(s,v)*values[u,v][k]
                            for u in range(r+1) for v in range(s+1))
                if delta < 0:
                    raise ArithmeticError(("negative difference", a,b,r,s,k,delta))


def check_band():
    """Check all initial dimensions, with original prices as the comparator."""
    count = 0
    for i in range(START, 2*START-1):
        for j in range(i, 2*i+1):
            current, trial = rectangle_prices(i, j), improved(i, j)
            for mode,w in enumerate(WIDTH):
                if DEN*(current[mode]-trial[mode]) < current[mode]+5*w*i*j:
                    raise ArithmeticError(("transport", i, j, mode))
            before, after = partial(i, j)
            if 8*(before-after) < i**3:
                raise ArithmeticError(("partial", i, j))
            count += 1
    return count


def tape(slot):
    """Apply the two external changes first on separate binary axes."""
    one, out = Tape(4), Tape(16)
    ext, inner = factor(slot, one)

    def layer(row, outside):
        ids = range(1, 5) if outside else ext
        wires = dict(zip(ids, row, strict=True))

        def read(j):
            return wires[j] if j > 0 else -wires[-j]

        for gate in ((0,) if outside else (1, 2, 3)):
            x, y, scale = one.gates[gate]
            if scale is not None:
                raise ArithmeticError("unexpected scaling")
            wires[5+gate] = out.add(read(x), read(y))
        return tuple(map(read, ext if outside else inner))

    # Axis u holds the high bits of the row and column, v the low bits.
    grid = [[1+4*(2*(u//2)+v//2)+2*(u%2)+v%2 for v in range(4)]
            for u in range(4)]
    for outside in (True, True, False, False):
        grid = list(zip(*(layer(row, outside) for row in grid), strict=True))
    out.outputs = [x for row in grid for x in row]
    if len(out.gates) != 41 or len(out.outputs) != 49:
        raise ArithmeticError("transported map sizes")
    return out


def check_tensor():
    """All 16³ block coefficients and an uneven, zero-padded (3,5,3) case."""
    left, right, test = map(tape, range(3))
    columns = [[op.apply([int(a == b) for a in range(16)]) for b in range(16)]
               for op in (left, right)]
    for i,j in ((4, 4), (3, 5)):
        x, y = half(half(i)), half(half(j))
        for a in range(i*j):
            row, h = divmod(a, j)
            u = columns[0][4*(row//x)+h//y]
            for b in range(j*i):
                k, col = divmod(b, i)
                v = columns[1][4*(k//y)+col//x]
                got = test.transpose([l*r*int(h%y == k%y) for l,r in zip(u, v)])
                want = [int(h == k and c == 4*(row//x)+col//x) for c in range(16)]
                if got != want:
                    raise ArithmeticError(("coefficient", i, j, a, b))


if __name__ == "__main__":
    check_tensor()
    induction()
    print("Two-level tensor verified. Initial shapes", check_band())
    print("All i >=", START, "with i <= j <= 2i. Denominators", DEN, PARTIAL_DEN)
