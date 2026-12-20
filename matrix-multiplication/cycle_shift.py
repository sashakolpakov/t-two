"""Move two section zeros so every nonunit weight can be paid on a leaf."""
from functools import cache
from itertools import product
from math import prod
from random import Random

from cycle_eight import AXES, CODES, LABELS, OMIT, ORDER, SLOTS, block, cost as ordinary, sign
from paired_six import along
from weighted_sections import kernels


def excluded(j, s):
    """On the first label pair swap the two input sections' prescribed zeros."""
    return 1-s if j < 2 and s < 2 else s


@cache
def cost(t):
    """Safe charges for the shifted six-label cycle at odd side t."""
    if t < 3 or not t % 2:
        raise ValueError("an odd digit length of at least three is required")
    r, l, m, _ = ordinary(t)
    # At each affected axis the old zero becomes a copy up to sign.
    shift = t*(t+1)**3
    block = (t+1)**4
    # Only the four right leaves omitting a label in group 0 can need a copy.
    return r, l+8*shift+8*block, m+12*shift+4*block, l+r-4*t**4


def needs_copy(c, s):
    return s < 2 and any(excluded(j, s) == 0 for j in OMIT[c][s])


def check_support():
    """The two kinds of nonunit factors force a single leaf within a star."""
    for s, count in enumerate((8, 12)):
        if sum(j < 2 for c in CODES for j in AXES[c][s]) != count:
            raise ArithmeticError("shift count")
    if [sum(needs_copy(c, s) for c in CODES) for s in SLOTS] != [8, 4, 0]:
        raise ArithmeticError("scaled leaf count")
    for point in product(range(4), repeat=6):
        live = [[c for c in CODES if all(point[j] != excluded(j, s) for j in AXES[c][s])]
                for s in SLOTS]
        if not all(live):
            continue
        for s in (0, 1):
            assigned = [j for j in LABELS if excluded(j, s) == 0 and point[j] == 0]
            if len(assigned) > 1:
                raise ArithmeticError("two foreign hits in a single slot")
            if assigned:
                if any(not needs_copy(c, s) for c in live[s]):
                    raise ArithmeticError("missing scaled leaf")
                if assigned[0]//2 == s:
                    raise ArithmeticError("nonunit point at a star center")
                for own in (2*s, 2*s+1):
                    if sum(own in OMIT[c][s] for c in live[s]) > 1:
                        raise ArithmeticError("would require a scaled star sum")
    print("all 4096 exclusion patterns checked")


def check_pairings(t):
    """Include cross pairings from different rows and all digit pairs."""
    w, _, bank = kernels(t)
    vectors = [[] for _ in SLOTS]
    for (_, _, s), matrix in bank.items():
        for v in zip(*matrix, strict=True):
            shifted = tuple(y-v[excluded(0, s)] for y in v)
            if any(sum(a*b for a,b in zip(w, x, strict=True)) for x in (v, shifted)):
                raise ArithmeticError("lost zero mean")
            vectors[s].append((v, shifted))
    pairs = 0
    for a, b in ((0, 1), (1, 2), (2, 0)):
        for (u, v), (x, y) in product(vectors[a], vectors[b]):
            if sum(h*(i*j-k*l) for h,i,j,k,l in zip(w, u, x, v, y, strict=True)):
                raise ArithmeticError("changed a mixed contraction")
            pairs += 1
    print(pairs, "pairings preserved at t =", t)


def shifted_values(t, v, c, s):
    """Apply the translations after the common block transforms."""
    side = t+2
    for axis, j in enumerate(AXES[c][s]):
        if excluded(j, s) == s:
            continue
        stride = side**(3-axis)
        out = [0]*len(v)
        for start in range(0, len(v), side*stride):
            for k in range(stride):
                base = start+k
                pivot = v[base+stride*excluded(j, s)]
                for x in range(side):
                    out[base+stride*x] = v[base+stride*x]-pivot
        v = out
    return v


def check_product(t):
    """Evaluate the shifted trilinear form with integer entries and cleared denominators."""
    q, n, side = t*t, 2*t*t, t+2
    rng = Random(2000+t)
    arrays = [[rng.randrange(-10, 11) for _ in range(n*n)] for _ in SLOTS]
    a, b, z = arrays
    want = sum(a[i*n+h]*b[h*n+j]*z[i*n+j] for i, h, j in product(range(n), repeat=3))
    w, scale, bank = kernels(t)
    common = {}
    leaves = {}
    for s in SLOTS:
        for c in CODES:
            u = block(c, s)
            if (s, u) not in common:
                row, inner, col = c >> 1 & 1, c >> 2, c & 1
                x, y = ((row, inner), (inner, col), (row, col))[s]
                v = [arrays[s][(x*q+i)*n+y*q+j] for i,j in product(range(q), repeat=2)]
                dims = [t]*4
                for axis, h in enumerate(k for k in ORDER[s] for _ in range(2)):
                    v = along(v, axis, bank[(*sorted(set(SLOTS)-{h}), s)], dims)
                common[s, u] = v
            v = shifted_values(t, common[s, u], c, s)
            leaves[c, s] = (v, [w[0]*x for x in v] if needs_copy(c, s) else None)
    total = count = 0
    for pt in product(range(side), repeat=6):
        active = [[c for c in CODES if all(pt[j] != excluded(j, s) for j in AXES[c][s])]
                  for s in SLOTS]
        if not all(active):
            continue
        count += 1
        values = []
        for s in SLOTS:
            scaled = any(pt[j] == 0 and excluded(j, s) == 0 for j in LABELS)
            stars = [0, 0]
            for c in active[s]:
                idx = 0
                for j in AXES[c][s]:
                    idx = side*idx+pt[j]
                stars[int(2*s in OMIT[c][s])] += sign(c,s)*leaves[c,s][scaled][idx]
            values.append(sum(stars))
        total += prod(values)
    if count != cost(t)[0] or total != scale**6*want:
        raise ArithmeticError((count, total, scale**6*want))
    print("shifted pairing agrees at order", n, "over", count, "points")


def example():
    r, l, m, z = cost(29)
    q, k = 2*29**2, 5
    # Seven real products of order five, plus maps of one transported binary step.
    bill = 7*r*225+k*k*(4*(l+m+z)+12*r+3*q*q)
    if 2*q*k < 16640 or bill >= 2014826699000:
        raise ArithmeticError("lost the 16640 improvement")
    print("real 16640", (r,l,m,z), bill, "saving", 2014826699000-bill)


if __name__ == "__main__":
    check_support()
    for length in (3, 5, 29):
        check_pairings(length)
    for length in (3, 5):
        check_product(length)
    example()
