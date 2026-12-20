"""Upgrade the complex comparison to a reference with square batches.

All digit sizes t >= 4 are covered. See eisenstein.md for the lifting argument.
The paired and rectangular batches in eisenstein_batches.py remain separate.
"""
from eisenstein import (BP, DEN, END, M, STARTS, build, exterior, finite,
                        induction, internal)
from section_total import BASES, batch_counts, positive_polynomial

METHODS = (12, 14, 23, 24, "centered")
# Point surplus, in units of 1/10000 per square entry, after a 0.4% margin.
SURPLUS = 2960


def progression(first, step, f):
    positive_polynomial([f(first+i*step) for i in range(10)])


def points(ref, inner):
    f, e = ref.value, inner.value
    if not (BP >= 40 and 9*DEN >= SURPLUS and 19*20 <= 10*40):
        raise ArithmeticError("incorrect tail allowance")
    for k in range(2, M):
        if (DEN-40)*f[k]-DEN*e[k] < SURPLUS*k*k:
            raise ArithmeticError(f"point surplus at {k}")
    if any(DEN*9*k*k + DEN*e[k] > (DEN-40)*f[k] for k in range(443, M)):
        raise ArithmeticError("unbatched whole-core margin")
    for k in range(2, 16):
        j = 8*k//7+1
        if (DEN*(f[k]-e[k])-20*f[j] < SURPLUS*k*k or 4*j*j > 9*k*k):
            raise ArithmeticError(f"small point growth at {k}")
    if not (8*442//7 == 505 and 3*169 >= 505 and (243, 25) in STARTS
            and (444, 40) in STARTS and 10*40 >= 19*20):
        raise ArithmeticError("finite coverage mismatch")
    if (DEN-40)*f[29]-DEN*e[29] != SURPLUS*29**2:
        raise ArithmeticError("expected equality at point order 29")
    print("Point surplus verified with equality at k=29")


def square(method, ref, inner):
    f = ref.value
    p = batch_counts(method, 4)[0]

    def charge(t, k, prices=f):
        _, r, a = batch_counts(method, t)
        return r*prices[k]+2*a*k*k

    # Every grid with k=1 can be replaced by p singles or a grid with k=8.
    for t in range(4, 25):
        if charge(t, 1) < p*f[t**3]:
            raise ArithmeticError("unit point")
    for start in range(25, 29):
        progression(start, 4, lambda t: charge(t, 1)-charge((t+1)//2, 8))

    # For v <= 169 the unbatched option dominates even at k > 1.
    for prices in (f, inner.value):
        for t in (4, 5):
            for k in (1, 2, 3):
                if charge(t, k, prices) < p*prices[min(169, k*t**3)]:
                    raise ArithmeticError("small side")
        for start in (6, 7):
            progression(start, 2, lambda t: charge(t, 1, prices)-p*prices[169])

    checked = 0
    for d, (rank, maps) in BASES.items():
        if rank+1 < p:
            continue
        if d < 3:
            raise ArithmeticError("unexpected outer base")
        groups = max(1, rank//p)

        def slack(t):
            _, r, a = batch_counts(method, t)
            return (groups*(SURPLUS*r-90*a)-(9*DEN*d*d+90*maps)*t**6)

        for start in (4, 5):
            progression(start, 2, slack)
        checked += 1
    print(method, "unit-point eliminations and both parities verified for", checked, "bases")


if __name__ == "__main__":
    real = build("moved", "real", END)
    ref = build("moved", "complex", END, real)
    inner = internal(real, END)
    induction(real, ref, inner)
    finite(ref, exterior(ref, inner))
    points(ref, inner)
    for method in METHODS:
        square(method, ref, inner)
