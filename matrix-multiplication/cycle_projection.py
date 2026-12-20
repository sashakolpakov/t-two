"""Project six-label cycle sums after deleting an ordered rectangle of digits."""
from collections import Counter
from functools import cache
from itertools import product

import cycle_eight
import cycle_shift
from cycle_eight import AXES, CODES, LABELS, OMIT, SLOTS


@cache
def counts(odd):
    """Weights of the three ordinary classes X, Y and the remaining digits.

    At an odd length first rename the exceptional values on group 0 by the
    swapped zeros. We ignore the pair test on any translated digit axis.
    """
    stars = []
    for s in SLOTS:
        col = []
        for c in CODES:
            axes = AXES[c][s]
            pairs = tuple((i, j) for i,j in (axes[:2], axes[2:])
                          if not (odd and s < 2 and min(i,j) < 2))
            own = next(u for u in OMIT[c][s] if u//2 == s)
            col.append((own % 2, axes, pairs))
        stars.append(col)

    coeff = [Counter() for _ in range(4)]
    for pt in product(range(6), repeat=6):
        live = []
        for s in SLOTS:
            size = [0, 0]
            for bit, axes, pairs in stars[s]:
                if any(pt[j] == s for j in axes):
                    continue
                if any(pt[i] == 3 and pt[j] == 4 for i,j in pairs):
                    continue
                size[bit] += 1
            if not any(size):
                break
            live.append(size)
        if len(live) != 3:
            continue
        x, y, u = pt.count(3), pt.count(4), pt.count(5)
        coeff[0][x,y,u] += 1
        for s, sizes in enumerate(live):
            if all(sizes):
                coeff[s+1][x,y,u] += 1
            for bit, size in enumerate(sizes):
                if size > 1 and pt[2*s+bit] == 5:
                    coeff[s+1][x,y,u-1] += size-1
    return coeff


@cache
def cost(t, a, b):
    """Return capacity, product count, two forward maps and one transpose."""
    if min(a,b) < 0 or a+b >= t-1:
        raise ValueError("reserve one unmarked ordinary value")
    q = 2*(t*t-a*b)
    r, *h = [sum(n*a**x*b**y*(t-1-a-b)**u for (x,y,u), n in poly.items())
             for poly in counts(t % 2)]
    old, left, right, test = (cycle_shift if t % 2 else cycle_eight).cost(t)
    previous = sum(v*(t-1)**i for i,v in enumerate(cycle_eight.ADDS))
    return (q, r, left-previous+h[0], right-previous+h[1],
            test-previous+h[2]+r-old+4*t**4-q*q)
