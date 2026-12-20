"""Reuse the same two-leaf sum at two projected cycle addresses.

In the first star of slot 0, omit label 0. At (i,j,j,k,l) the two
positive leaves read blocks 0,6 at (j,l,k,i),(j,k,l,i). At (j,k,l,i,i)
the two negative leaves read precisely those wires. The sign of the
entire negative pair can be moved outside the sum. This saves one gate
even when the projected addresses coincide. Rotating the groups and
flipping an even set of bits gives all six stars.

Run python3 -B -S cycle_alias.py to check signs, addresses and small
integer contractions, including the cut and translated cases.
"""
from itertools import product
from math import prod
from random import Random

import cycle_eight
import cycle_projection
import cycle_shift
from cycle_eight import AXES, CODES, LABELS, OMIT, ORDER, SLOTS, block, orientation, x
from paired_six import along
from weighted_sections import kernels


def sign(c, s):
    """On a negative partition the three signs multiply to (-1)^sum(own bits)."""
    return -1 if orientation(c) < 0 and x(c, s) else 1


def discount(t, a=0, b=0):
    """Return the three map discounts, before multiplying by the block areas.

    i,j are ordinary. If they avoid X and Y, k,l may use all nonslot
    symbols except a repeated exceptional value. Only k,l can be marked
    and they lie in the same group, hence never make an ordered pair.
    Otherwise allow just one marked class among all four variables.
    An unmarked ordinary symbol at the omitted center gives a retained
    completion of each address. The two foreign exceptions, if present,
    still exclude different slots after the odd group-0 interchange.
    """
    if min(a, b) < 0 or a+b >= t-1:
        raise ValueError("reserve one unmarked ordinary value")
    u = t-1-a-b
    pairs = u*u*((t+1)**2-2)
    for h in (u+a, u+b):
        pairs += (h*h-u*u)*((h+2)**2-2)
    # Only the test slot is free of translations at odd lengths.
    return (0, 0, 2*pairs) if t % 2 else (2*pairs,)*3


def cost(t, a=0, b=0):
    """Capacity, products, two forward maps and test transpose, with reuse."""
    if a or b:
        q, r, left, right, test = cycle_projection.cost(t, a, b)
    else:
        q = 2*t*t
        r, left, right, test = (cycle_shift if t % 2 else cycle_eight).cost(t)
    l, m, z = discount(t, a, b)
    return q, r, left-l, right-m, test-z


def addresses(s, bit, anchor, i, j, k, l):
    """Physical addresses in a star, including its common omitted coordinate."""
    def place(values):
        out = [None]*6
        for h, v in enumerate(values):
            g, b = divmod(h, 2)
            out[2*((s+g) % 3)+(b ^ (bit if g != 1 else 0))] = v
        return tuple(out)
    return place((anchor, i, j, j, k, l)), place((anchor, j, k, l, i, i))


def check_structure():
    """Verify every surviving partition and each individual wire identity."""
    cycle_eight.check_pairs()
    for codes in product(CODES, repeat=3):
        if len(set().union(*(OMIT[c][s] for s, c in enumerate(codes)))) == 6:
            def coefficient(f):
                return prod(f(c, s) for s, c in enumerate(codes))
            if coefficient(sign) != coefficient(cycle_eight.sign):
                raise ArithmeticError("changed partition coefficient")
    for s, bit in product(SLOTS, range(2)):
        p, q = addresses(s, bit, None, 'i', 'j', 'k', 'l')
        center = 2*s+bit
        if p[center] is not None or q[center] is not None:
            raise ArithmeticError("wrong star center")
        def wires(pt, direction):
            result = []
            for c in CODES:
                if center in OMIT[c][s] and orientation(c) == direction:
                    if sign(c, s) != (-1 if direction < 0 and bit else 1):
                        raise ArithmeticError("nonuniform star sign")
                    result.append((block(c, s), tuple(pt[h] for h in AXES[c][s])))
            return sorted(result)
        positive = wires(p, 1)
        if len(positive) != 2 or positive != wires(q, -1):
            raise ArithmeticError("different projected wires")


def check(t, a=0, b=0, *, routed=None):
    """Execute a dense trilinear fixture and recount the occupied projections."""
    side = t+2
    values = range(side)
    X, Y = range(3, 3+a), range(3+a, 3+a+b)
    digits = [(i, j) for i, j in product(range(t), repeat=2)
              if not (i+2 in X and j+2 in Y)]
    m = len(digits)
    n = 2*m
    rng = Random(71000+t)
    data = [[rng.randrange(-7, 8) for _ in range(n*n)] for _ in SLOTS]
    target = sum(data[0][i*n+h]*data[1][h*n+j]*data[2][i*n+j]
                 for i, h, j in product(range(n), repeat=3))
    weights, scale, bank = kernels(t, unit=t % 2 == 0)
    shifted = t % 2 and not routed
    route = t % 2 and routed
    leaves, shared, copies = {}, {}, {}
    for s, c in product(SLOTS, CODES):
        key = (s, block(c, s))
        if key not in shared:
            r, col = (c >> h & 1 for h in ORDER[s])
            v = [0]*t**4
            for i, (u, w) in enumerate(digits):
                for j, (y, z) in enumerate(digits):
                    v[((u*t+w)*t+y)*t+z] = data[s][(r*m+i)*n+col*m+j]
            dims = [t]*4
            for axis, h in enumerate(g for g in ORDER[s] for _ in range(2)):
                v = along(v, axis, bank[(*sorted(set(SLOTS)-{h}), s)], dims)
            shared[key] = v
        v = shared[key]
        leaves[s, c] = cycle_shift.shifted_values(t, v, c, s) if shifted else v
        if route and s < 2 and key not in copies:
            copies[key] = [weights[0]*value for value in v]
    if len(copies) != (8 if route else 0):
        raise ArithmeticError("incorrect number of weighted block copies")

    def read(pt, s, c):
        index = 0
        for h in AXES[c][s]:
            index = side*index+pt[h]
        if route and routed.scaled(pt,s):
            return copies[s,block(c,s)][index]
        return leaves[s, c][index]

    def live(pt, s, c):
        axes = AXES[c][s]
        if any(pt[h] == (cycle_shift.excluded(h, s) if shifted else s) for h in axes):
            return False
        for i, j in (axes[:2], axes[2:]):
            if shifted and s < 2 and min(i, j) < 2:
                continue
            if pt[i] in X and pt[j] in Y:
                return False
        return True

    # Make the positive sums once. A projected address can supply one
    # positive pair and one negative pair independently.
    alias = {}
    anchor = t+1
    for s, bit in product(SLOTS, range(2)):
        if shifted and s < 2:
            continue
        center = 2*s+bit
        ids = [c for c in CODES if center in OMIT[c][s]]
        for i, j, k, l in product(range(3, side), range(3, side), values, values):
            if s in (k, l) or k == l < 3 or (route and s == 1 and 0 in (k,l)):
                continue
            if ({i, j} & (set(X) | set(Y)) and
                    any(h in X for h in (i,j,k,l)) and any(h in Y for h in (i,j,k,l))):
                continue
            p, q = addresses(s, bit, anchor, i, j, k, l)
            pair = sum(read(p, s, c) for c in ids if orientation(c) > 0)
            if pair != sum(read(q, s, c) for c in ids if orientation(c) < 0):
                raise ArithmeticError("different pair values")
            for pt, direction in ((p, 1), (q, -1)):
                if not all(live(pt, s, c) for c in ids) or not all(
                        any(live(pt, h, c) for c in CODES) for h in SLOTS):
                    raise ArithmeticError("dead projection")
                key = center, pt, direction
                if key in alias:
                    raise ArithmeticError("double use of a pair")
                alias[key] = pair

    # Build the projected star values once at the ordinary anchor.
    stars = []
    savings, sums = [0]*3, [0]*3
    for center in LABELS:
        s, bit = divmod(center, 2)
        ids = [c for c in CODES if center in OMIT[c][s]]
        table = []
        for word in product(values, repeat=5):
            pt = word[:center]+(anchor,)+word[center:]
            active = [c for c in ids if live(pt, s, c)]
            if not active or not all(any(live(pt, h, c) for c in CODES)
                                     for h in SLOTS if h != s):
                table.append(None)
                continue
            positive, negative = ((center, pt, direction) for direction in (1, -1))
            sums[s] += len(active)-1
            if negative in alias:
                savings[s] += 1
            terms = []
            for key in (positive, negative):
                if key in alias:
                    terms.append(alias[key]*(-1 if bit and key == negative else 1))
                else:
                    terms.extend(sign(c, s)*read(pt, s, c) for c in active
                                 if orientation(c) == key[-1])
            table.append(sum(terms))
        stars.append(table)

    total = count = 0
    for pt in product(values, repeat=6):
        result, joins = [], []
        for s in SLOTS:
            terms = []
            for center in (2*s, 2*s+1):
                index = 0
                for h in LABELS:
                    if h != center:
                        index = side*index+pt[h]
                term = stars[center][index]
                if term is not None:
                    terms.append(term)
            if not terms:
                break
            result.append(sum(terms))
            joins.append(len(terms)-1)
        if len(result) == 3:
            count += 1
            total += (1 if route else prod(weights[h] for h in pt))*prod(result)
            for s in SLOTS:
                sums[s] += joins[s]
    if routed:
        if total != scale**6*target or tuple(savings) != routed.aliases(t,a,b):
            raise ArithmeticError("routed contraction or alias count")
        if (count, *sums) != routed.support(t,a,b):
            raise ArithmeticError("routed projections")
        print("routed cycle verified", (t,a,b), "charges", routed.cost(t,a,b))
        return
    if total != scale**6*target or tuple(savings) != discount(t, a, b):
        raise ArithmeticError("contraction or alias count")
    old, left, right, test = (cycle_shift if t % 2 else cycle_eight).cost(t)
    previous = sum(c*(t-1)**i for i, c in enumerate(cycle_eight.ADDS))
    maps = [z-previous+s-g for z, s, g in zip((left, right, test), sums, savings)]
    maps[2] += count-old+4*t**4-n*n
    if (n, count, *maps) != cost(t, a, b):
        raise ArithmeticError("projected costs")
    print("cycle verified", (t, a, b), "map discounts", savings)


if __name__ == "__main__":
    check_structure()
    for args in ((2,), (3,), (4, 1, 1), (5, 1, 1)):
        check(*args)
