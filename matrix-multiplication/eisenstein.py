"""Three real products, four inner sums and one shared coordinate change.

Integer proof against the reweighted T recursion with 3M and a single rim.
Standard library only. Verify coefficients, thresholds and induction conditions,
then print matched real arithmetic counts.
"""
from array import array
from itertools import product
from random import Random

from weighted_cover import Prices, build, check_growth, menu, rim_minimum, brute_force

M = 3401
END = 64*(M-1)
BP = 95
DEN = 10000
STARTS = ((138, 1), (163, 10), (243, 25), (287, 30), (391, 35),
          (444, 40), (632, 45), (851, 50))
SAMPLES = (137, 138, 163, 256, 512, 850, 851, 1024, 2048, 3072, 4096, 4608, 6144,
           8192, 16384, 32768, 65536)


def identities():
    for a, b, c, d, x, y in product((0, 1), repeat=6):
        u, v, w = (a, -b, b-a), (c, -d, d-c), (x+y, -x, -y)
        target = (a*c-b*d)*x+(a*d+b*c-b*d)*y
        for j in range(3):
            if sum(u[i]*v[i]*w[i] for i in range(j-3, j)) != target:
                raise ArithmeticError("common cyclic origin")
    ds = {(i*j+i*k+j*k)**2-4*i*j for i, j, k in product((-1, 1), repeat=3)}
    if ds != {-3, 5}:
        raise ArithmeticError("pencil discriminants")

    # A pair (x,y) stores x+y*sqrt(3). Encode at three times the true scale.
    def sub(p, q):
        return p[0]-q[0], p[1]-q[1]

    def mul(p, q):
        a, b = p
        c, d = q
        return a*c+3*b*d, a*d+b*c

    def encode(z):
        x, y = z
        return (3*x, y), (0, 2*y)

    def check(n, left, right):
        def mm(a, b):
            for i, j in product(range(n), repeat=2):
                terms = [mul(a[i*n+k], b[k*n+j]) for k in range(n)]
                yield tuple(map(sum, zip(*terms)))

        a, b = zip(*map(encode, left))
        c, d = zip(*map(encode, right))
        ps, qs = mm(a, c), mm(b, d)
        rs = mm(tuple(map(sub, a, b)), tuple(map(sub, c, d)))
        for pos, (p, q, r) in enumerate(zip(ps, qs, rs, strict=True)):
            i, j = divmod(pos, n)
            u, v = sub(p, q), sub(p, r)
            out = sub(mul((2, 0), u), v), mul((0, 1), v)
            re = im = 0
            for k in range(n):
                x, y = left[i*n+k]
                z, w = right[k*n+j]
                re += x*z-y*w
                im += x*w+y*z
            if out != ((18*re, 0), (18*im, 0)):
                raise ArithmeticError("wrong Cartesian product")

    for i, j in product(((1, 0), (0, 1)), repeat=2):
        check(1, [i], [j])
    rng = Random(138851)
    for n in (2, 3, 5, 8, 11):
        def sample():
            return [(rng.randrange(-8, 9), rng.randrange(-8, 9)) for _ in range(n*n)]
        check(n, sample(), sample())
    print("Three origins, discriminants, Cartesian coefficients and dense products verified")


def internal(real, limit):
    """Keep the same pair of coordinates through all real-coefficient maps."""
    opts = menu("moved")
    f, path = array("Q", [0]), array("b", [0])
    for n in range(1, limit+1):
        best, step = 3*real.value[n]+4*n*n, 1
        if n > 1:
            for d, rank, a in opts:
                m = (n-1)//d+1
                value = rank*f[m]+2*a*m*m
                if value < best:
                    best, step = value, d
            x, y, h = (n+2)//3, (n+1)//2, (n+5)//6
            hk = 15*(f[x]+4*f[h])+2*(34*x*y+36*x*x)
            if hk < best:
                best, step = hk, -1
        if best < f[-1]:
            raise ArithmeticError("nonmonotone inner price")
        f.append(best)
        path.append(step)
    return Prices(2, f, path)


def induction(real, ref, inner):
    """Verify the two simultaneous margins and the large-step constants."""
    check_growth(ref.value)
    if not (3*BP < DEN and 9*DEN >= 106*BP and 9*21*DEN >= 208*BP
            and 10*BP >= 19*STARTS[-1][1]):
        raise ArithmeticError("insufficient allowance")
    for d, r, a in menu("moved"):
        if not (2 <= d <= 64 and r >= d*d and a <= 53*(r-d*d)):
            raise ArithmeticError("base outside proof")
    for n in range(M, END+1):
        both = min(ref.value[n], 3*real.value[n]+5*n*n)
        if DEN*(inner.value[n]+9*n*n) > (DEN-BP)*both:
            raise ArithmeticError(f"induction margin at {n}")
    print(f"Both induction inequalities verified at every order {M}..{END}")


def exterior(ref, inner):
    values = array("Q", (min(old, new+9*n*n) for n, (old, new) in
                         enumerate(zip(ref.value, inner.value, strict=True))))
    return Prices(2, values, None)


def finite(ref, out):
    """A lower margin on every possible core avoids many exact optimizations."""
    start = STARTS[0][0]-1
    differences = [ref.value[i]-out.value[i] for i in range(8*(M-1)//7+1)]
    failures = {a-1: bp for a, bp in STARTS}
    exact = 0
    for n in range(start, len(differences)):
        wanted = max((bp for a, bp in STARTS if a <= n), default=0)
        lo = (7*n+7)//8
        if (n not in failures and
                DEN*min(differences[lo:n+1]) >= wanted*ref.value[n]):
            continue
        old, new = (rim_minimum(t, n)[0] for t in (ref, out))
        exact += 1
        if (old-new)*DEN < wanted*old:
            raise ArithmeticError(f"rim margin at {n}")
        if n in failures:
            if (old-new)*DEN >= failures[n]*old:
                raise ArithmeticError(f"preceding order also passes at {n}")
            print("Preceding order", n, old, new, "fails", failures[n], "bp")
    for n in (16, 64, 137, 138, 162, 242):
        for t in (ref, out):
            if brute_force(t, n) != rim_minimum(t, n)[0]:
                raise ArithmeticError("rim enumeration mismatch")
    print(f"Matched rim through {len(differences)-1}, {exact} pairs of exact minima")


def report(ref, inner, out, n):
    old, s, b = rim_minimum(ref, n)
    new, t, z = rim_minimum(out, n)
    step = "ordinary" if out.value[t] == ref.value[t] else inner.prefix(t)
    print(n, old, new, f"{1-new/old:.4%}", "reference", ref.prefix(s), s, b,
          "candidate", step, t, z)


if __name__ == "__main__":
    import sys
    orders = tuple(map(int, sys.argv[1:])) or SAMPLES
    if not all(1 <= n <= END for n in orders):
        raise ValueError(f"reports support orders 1 through {END}")
    identities()
    real = build("moved", "real", END)
    reference = build("moved", "complex", END, real)
    inner = internal(real, END)
    induction(real, reference, inner)
    result = exterior(reference, inner)
    finite(reference, result)
    for n in orders:
        report(reference, inner, result, n)
