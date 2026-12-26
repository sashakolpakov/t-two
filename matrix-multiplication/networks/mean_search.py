"""Exact term-energy search on the free-origin order-20 D2 maps.

Run python3 -B networks/mean_search.py >networks/mean-search.json.
For each slot take M to H M H^-1, restoring the answer by H^-1 C H.
Write J for the 10 by 10 all-ones matrix and I for an identity.
D = [[d,0],[a,1]], W = (-1,p)^T (p,1). Use
    H    = (D tensor I)(I + t W tensor J)
    H^-1 = (I - t W tensor J)(D^-1 tensor I).
W^2 = 0. Only the constant Fourier mode sees the second factor.

For a trilinear term F1,F2,F3 write lambda = product of Frobenius
norms. The objective is the sum of lambda^2. Its square root scales
the RMS error for isotropic independent inputs and uncorrelated equal
variance relative term noise with exact linear maps. No timing or
floating-point guarantee follows. Scores and comparisons use integer
arithmetic. Only the reported decimal summaries use floating point.
"""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from math import gcd, lcm, prod, sqrt, fsum
import os
from pathlib import Path
import sys

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shear_potential import axis


def factors(slot):
    """Evaluate each signed gate on all 400 basis inputs with one denominator."""
    t = axis(20, slot, pin=False, narrow=True)
    nums = [None, *np.eye(t.n, dtype=np.int64)]
    den = [1]*(t.n+1)

    def read(i):
        return nums[i] if i > 0 else -nums[-i]

    for x, y, c in t.gates:
        a = den[abs(x)]
        if y:
            b = den[abs(y)]
            d = lcm(a, b)
            z = read(x)*(d//a) + read(y)*(d//b)
        else:
            c = Q(c)
            d = a*c.denominator
            z = read(x)*c.numerator
        # Inductively operands are below 2^30 and multipliers below 2^20.
        assert d < 2**20 and (y or abs(c.numerator) < 2**20)
        assert np.abs(z).max() < 2**30
        nums.append(z)
        den.append(d)
    for i in t.outputs:
        d, z = den[abs(i)], read(i)
        g = gcd(d, int(np.gcd.reduce(z)))
        yield d//g, (z//g).reshape(2, 10, 2, 10).transpose(0, 2, 1, 3).reshape(4, 10, 10)


def signatures(slot):
    """Four Gram matrices per factor, one for each left/right frequency class."""
    pool = {}
    for d, z in factors(slot):
        # After reduction, each Gram entry is bounded by 10^4 * (2^20)^2.
        assert np.abs(z).max() < 2**20
        col, row = z.sum(axis=1), z.sum(axis=2)
        total = col.sum(axis=1)
        a = z.reshape(4, 100)
        # Apply J/10 and its orthogonal complement on each side. The
        # following Grams omit the common denominator (10*d)^2.
        mm = np.outer(total, total)
        mp = 10*(col @ col.T)-mm
        pm = 10*(row @ row.T)-mm
        pp = 100*(a @ a.T)-mm-mp-pm
        sig = ((10*d)**2, tuple(np.stack((mm, mp, pm, pp)).ravel().tolist()))
        yield pool.setdefault(sig, sig)


def model():
    # Materialize compact signatures one slot at a time, releasing each
    # evaluation table before allocating the next.
    slots = [list(signatures(i)) for i in range(3)]
    groups = Counter(zip(*slots, strict=True))
    assert sum(groups.values()) == 3990 and len(groups) == 60
    den = lcm(*(prod(d for d, _ in g) for g in groups))
    terms = [(n, den//prod(d for d, _ in g), [v for _, v in g]) for g, n in groups.items()]

    def score(D, Z, details=False):
        # H = D tensor I + Z tensor J. Its 2 by 2 restrictions are
        # D+10Z on the mean and D on every nonconstant mode.
        div = lcm(*(Q(x).denominator for x in (*D, *Z)))
        h = [tuple(int((x+f*y)*div) for x, y in zip(D, Z)) for f in (10, 0)]
        det, other = (a*d-b*c for a, b, c, d in h)
        assert det == other and det
        # A factor F transforms to H_left^T F H_right^-T. Contract its
        # block Gram with (L L^T) tensor (R R^T)^-1 in each sector.
        gram = [(a*a+b*b, a*c+b*d, c*c+d*d) for a, b, c, d in h]
        weight = []
        for (a,b,c), (e,f,g) in product(gram, repeat=2):
            weight.extend(np.kron(np.array([[a,b],[b,c]],dtype=object),
                                  [[g,-f],[-f,e]]).ravel().tolist())
        active = [(i, w) for i, w in enumerate(weight) if w]
        values = [(n, scale*prod(sum(v[i]*w for i,w in active) for v in vectors))
                  for n,scale,vectors in terms]
        divisor = den*det**6
        energy = Q(sum(n*m for n,m in values), divisor)
        if details:
            return energy, fsum(n*sqrt(m/divisor) for n,m in values)
        return energy
    return score


def gauge(a, p, t, d=2):
    return (d, 0, a, 1), (-d*p*t, -d*t, (p-a)*p*t, (p-a)*t)


def run():
    score = model()
    plain = gauge(0, 1, 0, d=1)
    base = score(*plain)

    def record(pair):
        D, Z = pair
        a,b,c,d = D
        e,f,g,h = Z
        inv = tuple(Q(v, a*d-b*c) for v in (d,-b,-c,a,h,-f,-g,e))
        # Checking the two invariant subspaces suffices to check the full inverse.
        for j in (0,10):
            left = np.array([x+j*y for x,y in zip(D,Z)], dtype=object).reshape(2,2)
            right = np.array([x+j*y for x,y in zip(inv,inv[4:])], dtype=object).reshape(2,2)
            assert np.array_equal(left @ right, np.eye(2, dtype=int))
        energy, growth = score(D, Z, True)
        return dict(D=list(map(str,D)), Z=list(map(str,Z)),
                    inverse_D=list(map(str,inv[:4])), inverse_Z=list(map(str,inv[4:])),
                    energy=str(energy), decimal=float(energy), rms_ratio=sqrt(energy/base),
                    sum_norms=growth)

    # All triples in this box, with ties broken by lexicographic order.
    grid = {}
    for k,j,r in product(range(6), range(9), range(25)):
        pair = gauge(Q(k,16), Q(j,4), Q(r,256))
        grid[k,j,r] = score(*pair)
    winners = {}
    for name, coords in (("fixed", [u for u in grid if u[:2]==(0,4)]), ("free", list(grid))):
        k,j,r = min(coords, key=grid.get)
        winners[name] = dict(count=len(coords), k=k, j=j, r=r,
                             result=record(gauge(Q(k,16), Q(j,4), Q(r,256))))
    return dict(order=20, rank=3990, formula="H = D tensor I + Z tensor J, row-major",
                raw=record(plain), diagonal=record(gauge(0,1,0)),
                undo_shear=record(((2,0,0,1), (0,0,Q(-1,8),0))),
                mean=record(gauge(0,1,Q(1,16))),
                tilted=record(gauge(Q(1,8),1,Q(1,16))),
                box="d=2, a=k/16, p=j/4, t=r/256 for k=0..5, j=0..8, r=0..24",
                fixed="k=0, j=4", winners=winners)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    print(json.dumps(run(), indent=2, allow_nan=False))
