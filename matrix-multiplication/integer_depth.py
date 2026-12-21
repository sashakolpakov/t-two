"""Rational Strassen lower envelope, finite circuit comparison and uniform tail."""
from fractions import Fraction
from strassen_bound import START, table


# First seven columns correspond to START, last two are the shifted
# base reduction and the uniform reduction starting at 49149.
CUTS = {
    (1,6): (1259,1592,1749,1931,2152,2324,2593, 2581,2732),
    (1,5): (868,1210,1372,1595,1797,1942,2303, 2290,2447),
    (1,4): (427,779,948,1128,1304,1520,1809, 1794,1961),
    (2,6): (758,1038,1179,1392,1847,2080,2291, 2282,2439),
    (2,5): (364,653,773,1083,1491,1794,1974, 1964,2128),
    (2,4): (-220,83,235,492,1060,1250,1516, 1507,1680),
}


def shifted(n, w, c):
    """Numerator, denominator and minimizing depth of D(n) = H(n) + cw n²."""
    b = 2*(2*w - 1)
    a = w*(c - 1)
    k = 0
    while b*n > (6*a << k):
        k += 1
    # Consecutive terms decrease up to k, then increase, with possible ties.
    assert k == 0 or (6*a << (k - 1)) < b*n
    return 7**k*n*n*(b*n + (a << k)), 1 << (3*k), k


def saving_floor(pair):
    num, den, _ = pair
    return 10000 - (10000*num + den - 1)//den


def largest(pair, num, den, n):
    assert num > 0 and den > 0
    return (num, den, n) if pair is None or num*pair[1] > den*pair[0] else pair


def compare(costs, w, c):
    lo, end = START[-1], 4*(START[-1] - 1)
    assert min(costs) == 256 and max(costs) == end and len(costs) == end - 255
    bands = [None]*len(START)
    tail = None
    j = 0
    for n in range(START[0], end + 1):
        if j+1 < len(START) and n >= START[j+1]:
            j += 1
        u = costs[n]
        p, q, _ = shifted(n, w, c)
        bands[j] = largest(bands[j], u*q, p - c*w*n*n*q, n)
        if n >= lo:
            r, s, k = shifted(n-1, w, c)
            x, y, h = shifted(4*(n-1), w, c)
            assert h == k+2 and x*s == 49*r*y
            tail = largest(tail, (16*u + 205*w*n*n)*s, 16*r, n)
    # For levels beyond the finite range the first child inequality uses
    # 48/49 times the worst shifted ratio in the whole terminal band.
    limit = Fraction(*tail[:2])
    assert 0 < limit < 1 and 205 >= 16*c
    assert Fraction(48,49)*limit <= Fraction(*bands[-1][:2])
    for j in reversed(range(len(bands)-1)):
        bands[j] = largest(bands[j], *bands[j+1])
    return bands, tail


def one_replacement():
    """No finite circuit table is needed for this split-only comparison."""
    for c, expected in [(6,[75,130,162,173,180]), (5,[48,115,153,168,175])]:
        cuts = []
        for m in (256,512,1024,1536,2048):
            p,q,k = shifted(m, 1, c)
            h = Fraction(p, q*m*m) - c
            z = 3*c*(7 + (2-Fraction(1,m))**2)
            assert h > 0 and 0 < z <= 198 and 49*410 > 48*198
            cuts.append(10000*(h+z-410)//(49*h+z))
        assert cuts == expected
        print(3*c, "one replacement in basis points", cuts)


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    assert 205*(48-16) == 410*16
    one_replacement()
    counts = table()
    for (w,c), expected in CUTS.items():
        bands, tail = compare(counts[w], w, c)
        gains = [saving_floor(v) for v in bands]
        assert tuple(gains) == expected[:-2]
        print(("real" if w == 1 else "complex"), 3*c, "basis points", gains)
        print("  tightest orders", [x[2] for x in bands])
        bp = saving_floor(tail)
        assert bp == expected[-2]
        assert saving_floor(((10000-bp)*48, 10000*49, None)) == expected[-1]
        assert Fraction(10000-bp, 10000)*Fraction(48,49) <= Fraction(*bands[-1][:2])
        print("  shifted base", bp, "at", tail[2], "then", [
            saving_floor(((10000-bp)*48**k, 10000*49**k, None)) for k in (1,2,3)])


if __name__ == "__main__":
    main()
