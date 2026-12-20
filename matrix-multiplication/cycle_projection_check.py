"""Check the cycle restrictions by reading the actual section columns.

The large-size formula projects with an ordinary completion. Here we take a
union over every completion, even when some are redundant.
"""
from itertools import product

import cycle_eight
import cycle_shift
from cycle_eight import AXES, CODES, LABELS, OMIT, ORDER, SLOTS
from cycle_projection import cost
from weighted_sections import kernels


def literal(t, a, b):
    side = t+2
    first = range(3, 3+a)
    second = range(3+a, 3+a+b)
    _, _, bank = kernels(t, unit=t % 2 == 0)
    # Read the actual digit columns, also after translation on the odd cycle.
    keep = [[[None]*2 for _ in CODES] for _ in SLOTS]
    for s in SLOTS:
        for c in CODES:
            for j, h in enumerate(ORDER[s]):
                i1, i2 = AXES[c][s][2*j:2*j+2]
                m = bank[(*sorted(set(SLOTS)-{h}),s)]
                pivot = (cycle_shift.excluded(i1, s) if t % 2 else s,
                         cycle_shift.excluded(i2, s) if t % 2 else s)
                # The first physical column corresponds to the remaining
                # exceptional value. Ordinary values are 3, ..., t+1.
                allowed = [(u,v) for u,v in product(range(t),repeat=2)
                           if u+2 not in first or v+2 not in second]
                if len(allowed) != t*t-a*b:
                    raise ArithmeticError("pair capacity")
                data = []
                for x,y in product(range(side), repeat=2):
                    actual = any((m[x][u]-m[pivot[0]][u]) and
                                 (m[y][v]-m[pivot[1]][v]) for u,v in allowed)
                    charged = (x != pivot[0] and y != pivot[1] and
                               (pivot != (s,s) or x not in first or y not in second))
                    if actual and not charged:
                        raise ArithmeticError(("removed live entry", t,s,c,j,x,y))
                    data.append(charged)
                keep[s][c][j] = (i1, i2, data)
    tables = [bytearray(side**5) for _ in LABELS]
    adds = [0,0,0]
    rank = 0
    owners = [[next(i for i in OMIT[c][s] if i//2 == s) for c in CODES]
              for s in SLOTS]
    for pt in product(range(side), repeat=6):
        leaves = [0]*6
        for s in SLOTS:
            for c, pair in enumerate(keep[s]):
                (i,j,x), (k,l,y) = pair
                if x[side*pt[i]+pt[j]] and y[side*pt[k]+pt[l]]:
                    leaves[owners[s][c]] |= 1 << c
            if not (leaves[2*s] or leaves[2*s+1]):
                break
        else:
            rank += 1
            for s in SLOTS:
                adds[s] += bool(leaves[2*s] and leaves[2*s+1])
            for h, flags in enumerate(leaves):
                if flags:
                    index = 0
                    for j in LABELS:
                        if j != h:
                            index = index*side+pt[j]
                    tables[h][index] |= flags
    for h in LABELS:
        adds[h//2] += sum(x.bit_count()-1 for x in tables[h] if x)
    q = 2*(t*t-a*b)
    base = (cycle_shift if t % 2 else cycle_eight).cost(t)
    before = sum(v*(t-1)**i for i,v in enumerate(cycle_eight.ADDS))
    expected = (q,rank,base[1]-before+adds[0],base[2]-before+adds[1],
                base[3]-before+adds[2]+rank-base[0]+4*t**4-q*q)
    if cost(t,a,b) != expected:
        raise ArithmeticError((cost(t,a,b), expected))
    print("verified all pair supports and projected sums", t,a,b,expected)


if __name__ == "__main__":
    for t in range(4,65):
        original = (cycle_shift if t % 2 else cycle_eight).cost(t)
        if cost(t,0,0)[1:] != original:
            raise ArithmeticError("full-cycle mismatch")
    for params in ((4,1,1),(5,1,2),(6,2,1)):
        literal(*params)
    q, r, l, m, z = cost(25,1,10)
    if 3*q != 3690 or 45*r+9*(l+m+z) != 31852148616:
        raise ArithmeticError("real order 3686")
