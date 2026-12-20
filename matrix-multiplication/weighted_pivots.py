"""Choose a summation axis per required address type on weighted grids.

x marks sums, y exceptional digit copies, all other active axes ordinary.
On odd grids use this only on slot zero, where both active slots exclude
zero from the possible digits.
"""
from collections import Counter
from functools import cache
from itertools import product
from math import prod
from random import Random

from centered import bits
from live_fibres import FULL, ROWS, polynomials, terminal, value
from weighted_sections import kernels


def plan(p, row, s):
    axes, live = terminal(p, row, s)
    if axes != FULL ^ row[s]:
        raise ArithmeticError("expected weighted axes")
    need = set(live)
    pivots = {}
    for k in range(6,0,-1):
        for x,y in sorted(need):
            if x.bit_count() != k:
                continue
            def children(j):
                b = 1 << j
                return {(x ^ b,y), (x ^ b,y | b)}
            j = min(bits(x), key=lambda i: (len(children(i)-need), i))
            pivots[x,y] = j
            need.update(children(j))
    have = {(0,y) for x,y in need if not x}
    for (x,y), j in reversed(pivots.items()):
        b = 1 << j
        if not (x & b and (x ^ b,y) in have and (x ^ b,y | b) in have):
            raise ArithmeticError("missing summand")
        have.add((x,y))
    if not have.issuperset(live):
        raise ArithmeticError("missing output")
    return pivots


@cache
def counts(p):
    data = []
    for s in range(3):
        poly = Counter()
        for row in ROWS[p]:
            poly.update(6-(x|y).bit_count() for x,y in plan(p, row, s))
        data.append(tuple(poly[j] for j in range(6)))
    return data


@cache
def discount(p, t):
    if p not in (23,24) or t < 4:
        raise ValueError("weighted grid")
    old = polynomials(p, 4 if t == 4 else 8)
    save = [(t-1)*(value(a,t)-value(b,t)) for a,b in zip(old, counts(p), strict=True)]
    if t % 2:
        # No input scaling in slot zero. Keep the other two slots intact.
        save = [save[0]+p*((t+1)**6-t**6), 0, 0]
    if sum(save) <= 0 or min(save) < 0:
        raise ArithmeticError(("pivot schedule", p, t))
    return tuple(save)


def check(p, row, s, t):
    """Compare every scheduled entry with a literal tensor-product map."""
    w, _, bank = kernels(t, unit=t % 2 == 0)
    axes = bits(FULL ^ row[s])
    data, digit, signs, partner = {}, {}, {}, {}
    for j in axes:
        h = next(r for r in range(3) if r != s and not row[r] >> j & 1)
        partner[j] = h
        digit[j] = [i for i in range(t+2) if i not in (s,h)]
        signs[j] = [-w[v]//w[h] for v in digit[j]]
        if set(signs[j])-{-1,1}:
            raise ArithmeticError("unexpected scale")
        data[j] = bank[min(s,h),max(s,h),s]
    rng = Random(p*1000+s*100+t)
    raw = {k:rng.randint(-9,9) for k in product(range(t), repeat=6)}
    # In the second active slot D has a signed copy at the digit itself.
    entries = {}
    for k,v in raw.items():
        key = tuple(digit[j][i] for j,i in zip(axes,k))
        coeff = prod(data[j][u][i] for j,u,i in zip(axes,key,k))
        if abs(coeff) != 1:
            raise ArithmeticError("copy scale")
        entries[key] = coeff*v
    for (x,y), j in reversed(plan(p, row, s).items()):
        choices = [(partner[h],) if x>>h&1 else
                   (digit[h][0],) if y>>h&1 else digit[h][1:] for h in axes]
        pos = axes.index(j)
        for key in product(*choices):
            entries[key] = sum(sign*entries[key[:pos]+(u,)+key[pos+1:]]
                               for u,sign in zip(digit[j],signs[j], strict=True))
    direct = raw
    for k,j in enumerate(axes):
        coords = {key[:k]+key[k+1:] for key in direct}
        direct = {u[:k]+(v,)+u[k:]:sum(a*direct[u[:k]+(i,)+u[k:]]
                                      for i,a in enumerate(data[j][v]))
                  for u in coords for v in range(t+2) if v != s}
    if any(direct[k] != v for k,v in entries.items()):
        raise ArithmeticError("changed weighted leaf")


if __name__ == "__main__":
    for p in (23,24):
        for t in range(4,43):
            discount(p,t)
        for r in ROWS[p]:
            for s in range(3):
                check(p,r,s,2)
        check(p,ROWS[p][0],0,3)
        print(p, "weighted leaves verified, savings at 8", discount(p,8))
