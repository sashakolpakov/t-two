"""A matched complex comparison including rectangular and paired batches.

See transported.md. Verify each reference separately to limit working memory.
All quantitative checks use integers. No numerical matrix allocation.
"""
from functools import lru_cache

from eisenstein import exterior
from eisenstein_square import METHODS, progression
from section_arithmetic import cost
from section_total import batch_counts
from transported import coefficients, options, prices
from weighted_cover import rim_minimum

DEN = 10000
CSTART = 161
# depth -> (max base, start of real induction, real target in millionths,
#           first real rim order, first complex rim order, complex basis points)
RUNS = {0: (64, 700, 10000, 28, 124, 20),
        4: (1024, 257, 960, 259, 165, 2)}


def paired(p, f):
    """The two real Winograd steps can stay independent below side 700."""
    for t in range(4, 8):
        r, l, m, z = cost(p, t)
        q = t**3
        for k in range(1, (350+q-1)//q+1):
            if r*f[k]+(l+m+z)*k*k < p*f[min(350, k*q)]:
                raise ArithmeticError("small paired batch")

    def gap(t):
        r, l, m, z = cost(p, t)
        return r*f[1]+l+m+z-p*f[350]

    progression(8, 1, gap)


@lru_cache(maxsize=2048)
def rectangle_prices(i, j):
    """Real, Cartesian and encoded costs. All allow padded Winograd recursion."""
    w = (2*j-1)*i*i
    if i > 1:
        m, l = (i+1)//2, (j+1)//2
        a = 8*m*l+7*m*m
        wr, pr, er = rectangle_prices(m, l)
        w = min(w, 7*wr+a)
    p = min((8*j-2)*i*i, 3*w+2*i*j+3*i*i)
    e = 3*w+2*i*j+2*i*i
    if i > 1:
        p = min(p, 7*pr+2*a)
        e = min(e, 7*er+2*a)
    return w, p, e


def point(i, j):
    return rectangle_prices(i, j)[1]


def rectangle_induction():
    # For m>=48, the real classical branch loses. The seven child
    # allowances also cover the odd edges and enlarged Winograd maps.
    if not (2*48 > 24+12 and (3*2300-90*23)*48 >= 22*DEN):
        raise ArithmeticError("rectangular induction constants")
    low = (DEN,)
    for i in range(2, 96):
        for j in range(i, (3*i+1)//2+1):
            _, p, e = rectangle_prices(i, j)
            a, b = (8*i+6)//7, (8*j+6)//7
            excess = (DEN*(p-e)-20*point(a,b))//(i*i)
            if excess < (5000 if i < 10 else 2300) or 2*a > 3*i or b > 2*i:
                raise ArithmeticError(f"rectangle point {i} by {j}")
            low = min(low, (excess, i, j))
    print("Rectangle point surplus in ten-thousandths", low)


def rectangular(p, f):
    def grid(t, i, j):
        r, l, m, z = cost(p, t)
        return r*point(i, j)+2*((l+m)*i*j+z*i*i)

    for j in (1, 2):
        for t in range(4, 26):
            n = min(3, 2*j)*t**3
            x, h = (n+2)//3, (n+5)//6
            if grid(t, 1, j) < p*(f[x]+4*f[h]+2*x*x):
                raise ArithmeticError("unit rectangle")
        for start in range(26, 30):
            progression(start, 4, lambda t: grid(t, 1, j)-grid((t+1)//2, 8, 8*j))

    # When i>=10 at least one unpacked term supplies 14 i^2 t^6.
    if not ((18*DEN-90)*81 >= 14*DEN*100 and 9*4**3 >= 2*CSTART and
            20*178*9 <= 4*DEN):
        raise ArithmeticError("rectangular constants")
    for surplus, linear, outside in ((5000,120,82), (2300,100,68)):
        def gap(t):
            r, l, m, z = cost(p, t)
            return surplus*r-linear*(l+m+z)-outside*DEN*t**6

        progression(4, 1, gap)


def squares(method, f, bases):
    p = batch_counts(method, 4)[0]

    def grid(t, k):
        _, r, a = batch_counts(method, t)
        return r*f[k]+2*a*k*k

    for t in range(4, 26):
        if grid(t, 1) < p*f[t**3]:
            raise ArithmeticError("unit square")
    for t in range(26, 30):
        progression(t, 4, lambda u: grid(u, 1)-grid((u+1)//2, 8))

    # For v<=64 a group never beats its constituent products.
    for t in (4, 5):
        progression(t, 2, lambda u: grid(u, 1)-p*f[64])
    for d, rank, maps, _, _ in bases:
        if rank+1 < p:
            continue
        if d < 3:
            raise ArithmeticError("unexpected base")
        groups = max(1, rank//p)

        def slack(t):
            _, r, a = batch_counts(method, t)
            return groups*(2960*r-90*a)-(9*DEN*d*d+90*maps)*t**6

        for start in (4, 5):
            progression(start, 2, slack)


def finite(ref, candidate, lo, hi, bp):
    worst = (DEN,)
    for n in range(lo, hi+1):
        old, new = (rim_minimum(t, n)[0] for t in (ref, candidate))
        if DEN*(old-new) < bp*old:
            raise ArithmeticError(f"finite rim failure at {n}, {old} and {new}")
        worst = min(worst, (DEN*(old-new)//old, n))
    print("Rim", lo, hi, "minimum bp rounded down", worst)


def growth(f, first, last, tenths):
    if 10*(8*first+7)**2 > tenths*(7*first)**2:
        raise ArithmeticError("map growth")
    worst = max(((10**6*f[8*k//7+1]+f[k]-1)//f[k], k) for k in range(first, last+1))
    if worst[0] > tenths*100000:
        raise ArithmeticError(f"growth {worst}")
    print("Growth", first, last, "upper millionths", worst)


def verify(depth, *, reference_four=None, revised_four=None):
    width, m, ppm, start_real, start_complex, bp = RUNS[depth]
    bases = options(False, depth, four=reference_four)
    if (max(o[0] for o in bases) != width or
            any(not (d*d <= r and 0 <= a <= 53*(r-d*d)) for d,r,a,_,_ in bases)):
        raise ArithmeticError("base assumptions")
    if any((d,r,b,i,j) != (d1,r1,min(b,b1),i1,j1)
           for (d,r,b,i,j), (d1,r1,b1,i1,j1)
           in zip(options(True, depth, four=revised_four), bases, strict=True)):
        raise ArithmeticError("unmatched square options")
    print("Reference depth", depth, "square choices", len(bases), flush=True)
    real_end = width*(m-1)
    end = width*(CSTART-1)
    real = prices(8*real_end//7+1, False, depth, four=reference_four)
    better = prices(real_end, four=revised_four)
    growth(real.value, m, real_end, 16)
    least = min(((real.value[n]-better.value[n])*10**6//(real.value[n]+53*n*n), n)
                for n in range(m, real_end+1))
    if least[0] < ppm or ppm < 480*bp or not (53*21 >= 104 and 53 >= 5):
        raise ArithmeticError(f"real induction {least}")
    print("Real", m, real_end, "minimum millionths", least)
    # 1%/1.6 or 0.096%/1.6 of the entire optimized real bill.
    real_bp = 30 if depth == 0 else 6
    if 100*real_bp*16 > 10*ppm:
        raise ArithmeticError("real rim allowance")
    finite(real, better, start_real, 8*(m-1)//7, real_bp)
    for p in (12, 14):
        paired(p, real.value)
    print("Paired small cores and tail constants verified", flush=True)

    # The real arrays already contain all values needed in the complex proof.
    # Retain enough extra entries for the finite grid eliminations at t=25.
    limit = max(end, 25**3)
    ref = prices(limit, False, depth, real, four=reference_four)
    inner = prices(limit, True, 4, better, encoded=True, four=revised_four)
    f, e = ref.value, inner.value
    growth(f, 16, 16*width, 19)
    least = min(((f[n]-e[n]-9*n*n)*10**6//f[n], n) for n in range(CSTART, end+1))
    if least[0] < 4000 or 40*106 > 9*DEN or 40*208 > 9*DEN*21:
        raise ArithmeticError(f"complex induction {least}")
    print("Complex", CSTART, end, "minimum millionths", least)
    finite(ref, exterior(ref, inner), start_complex, 8*(CSTART-1)//7, bp)
    if 8*(CSTART-1)//7 > 3*64 or bp > 20:
        raise ArithmeticError("small core range")
    for k in range(2, CSTART):
        if (DEN-38)*f[k]-DEN*e[k] < 2960*k*k:
            raise ArithmeticError(f"square point {k}")
        if k < 16:
            j = 8*k//7+1
            if DEN*(f[k]-e[k]) < 20*f[j]+2960*k*k or 4*j*j > 9*k*k:
                raise ArithmeticError("point growth")
    for method in METHODS:
        squares(method, f, bases)
    for p in (12, 14):
        rectangular(p, f)
    print("All square, paired and rectangular grid checks passed", flush=True)


if __name__ == "__main__":
    import sys
    coefficients()
    rectangle_induction()
    for d in tuple(map(int, sys.argv[1:])) or (0, 4):
        verify(d)
