"""Coordinated zero padding for the two-exclusion grids.

Remove a square of marked digits in each index. Count projected addresses
by the number of marked and remaining ordinary coordinates, not by t^9.
"""
from collections import Counter
from functools import cache
from itertools import product

from centered import bits
from live_fibres import revised, savings
from projected_grid import EXPECTED, GRIDS


def pairs(p):
    rows, _, centers = GRIDS[p]
    cuts = []
    for row in rows:
        chosen = []
        for omit in row:
            major = max((omit & c for c in centers), key=int.bit_count)
            if major.bit_count() < 2:
                raise ArithmeticError("no centered pair")
            chosen.append(sum(1 << j for j in bits(major)[-2:]))
        for s, c in enumerate(centers):
            if sum(j != s and pair & c == pair for j, pair in enumerate(chosen)) != 1:
                raise ArithmeticError("no unique pair in center")
        cuts.append(tuple(chosen))
    return cuts


@cache
def polynomial(p):
    rows, trees, centers = GRIDS[p]
    cuts = pairs(p)
    letters = [tuple(s for s, c in enumerate(centers) if not (c >> j & 1))
               for j in range(9)]
    filters, nodes = [], []
    for s, tree in enumerate(trees):
        col = [row[s] for row in rows]
        visible = [sum(1 << i for i, omit in enumerate(col) if d & omit == d)
                   for d in range(512)]
        allowed = [sum(1 << i for i, cut in enumerate(cuts)
                       if not any(a & h == a for j, a in enumerate(cut) if j != s))
                   for h in range(512)]
        filters.append((visible, allowed))
        edges = []

        def visit(node):
            if isinstance(node, int):
                return 1 << node, col[node]
            (a, i), (b, j) = (visit(child) for child in node)
            edges.append((a, b, i & j, (i & j).bit_count()))
            return a | b, i & j
        visit(tree)
        nodes.append(edges)

    freq = [Counter() for _ in range(4)]
    for word in product(range(4), repeat=9):
        d = [0]*4
        for j, state in enumerate(word):
            if state != 3:
                d[3 if state == 2 else letters[j][state]] |= 1 << j
        h = d[3]
        ids = [visible[d[j]] & allowed[h] for j, (visible, allowed) in enumerate(filters)]
        if not all(ids):
            continue
        occupied = d[0] | d[1] | d[2] | h
        u, m = 9-occupied.bit_count(), h.bit_count()
        freq[0][u, m] += 1
        for s, mask in enumerate(ids):
            poly = freq[s+1]
            for a, b, omitted, size in nodes[s]:
                if not occupied & omitted and a & mask and b & mask:
                    poly[u-size, m] += 1
    if any(tuple(poly[i, 0] for i in range(10)) != ref
           for poly, ref in zip(freq, EXPECTED[p], strict=True)):
        raise ArithmeticError("unmarked coefficients")
    return freq


@cache
def cost(p, t, a):
    """Return new capacity q and point / three scalar map charges."""
    if not 0 <= a <= t-2:
        raise ValueError("reserve an unmarked ordinary point")
    if not a:
        return (t**3, *revised(p, t))
    q = t**3-t*a*a
    r, *h = [sum(n*(t-1-a)**u*a**m for (u, m), n in poly.items())
             for poly in polynomial(p)]
    full = p*(t-1)*t**3*((t+1)**3-t**3)
    restricted = p*q*((t-1)*((t+1)**3-t**3)-(3*t+1)*a*a)
    bills = [v+min(restricted, full-saving)
             for v, saving in zip(h, savings(p, t), strict=True)]
    bills[2] += r-p*q*q
    return q, r, *bills


def hybrid_pairs():
    """Change only the two rows in which every triple is a center group."""
    chosen = pairs(14)
    chosen[4], chosen[10] = (132, 40, 257), (257, 130, 24)
    rows, _, centers = GRIDS[14]
    for row, pick in zip(rows, chosen, strict=True):
        for mask, pair in zip(row, pick, strict=True):
            if pair.bit_count() != 2 or pair & mask != pair or not any(
                    c & pair == pair for c in centers):
                raise ArithmeticError("invalid pair")
    return chosen


@cache
def special_coefficients(p, colors, *, rectangular=False, hybrid=False):
    """Bit sets represent all patterns on seven labels, sliced on the last two.

    States 0,1 exclude the partners in slot order. The next states mark
    ordinary points, and the last groups all unmarked ordinary points.
    """
    if colors not in (0, 1, 2):
        raise ValueError("invalid number of colors")
    rows, trees, centers = GRIDS[p]
    if rectangular and colors != 2:
        raise ValueError("need two marks for the contracted index")
    if hybrid and (p != 14 or colors != 2 or rectangular):
        raise ValueError("use the 14-row hybrid square rule")
    radix = colors+3
    all_bits = (1 << radix**7)-1
    base = []
    for j in range(7):
        step = radix**j
        unit = (all_bits//((1 << (step*radix))-1))*((1 << step)-1)
        base.append([unit << (step*i) for i in range(radix)])
    classes = [all_bits]
    for state in base:
        counts = [0]*(len(classes)+1)
        for i, mask in enumerate(classes):
            counts[i] |= mask & ~state[-1]
            counts[i+1] |= mask & state[-1]
        classes = counts
    selected = hybrid_pairs() if hybrid else pairs(p)
    coeff = [[0]*10 for _ in range(4)]
    for last in product(range(radix), repeat=2):
        states = base+[[all_bits if x == i else 0 for i in range(radix)] for x in last]
        exclusion = [[0]*9 for _ in range(3)]
        for j, state in enumerate(states):
            a, b = (s for s, c in enumerate(centers) if not (c >> j & 1))
            exclusion[a][j], exclusion[b][j] = state[:2]
        present = [[], [], []]
        for row, cuts in zip(rows, selected, strict=True):
            deletes = []
            for index, (omit, pair) in enumerate(zip(row, cuts, strict=True)):
                i, j = bits(pair)
                k = (omit ^ pair).bit_length()-1
                either_i = sum(states[i][2:-1])
                either_j = sum(states[j][2:-1])
                if rectangular:
                    # O_2 contracts. Its two marked digits need not match.
                    if index == 2:
                        deletes.append(either_i & either_j)
                    else:
                        deletes.append(states[i][2] & states[j][2])
                else:
                    bad = (states[i][2] & either_j) | (states[j][2] & either_i)
                    cut = bad & ~(states[k][0] | states[k][1])
                    if hybrid:
                        cut |= states[i][2] & states[j][2]
                    deletes.append(cut)
            for s in range(3):
                mask = all_bits
                for j in bits(511 ^ row[s]):
                    mask &= ~exclusion[s][j]
                for h in range(3):
                    if h != s:
                        mask &= ~deletes[h]
                present[s].append(mask)
        keep = all_bits
        for column in present:
            union = 0
            for mask in column:
                union |= mask
            keep &= union

        def add(slot, mask):
            for i, kind in enumerate(classes):
                coeff[slot][i+last.count(radix-1)] += (mask & kind).bit_count()

        add(0, keep)
        for s, tree in enumerate(trees):
            def visit(node):
                if isinstance(node, int):
                    return present[s][node], rows[node][s]
                (m, u), (n, v) = (visit(child) for child in node)
                need = keep & m & n
                # An s-exclusion at every common omission of the node
                # preserves the node and can only help the other slots.
                for j in bits(u & v):
                    need &= exclusion[s][j]
                add(s+1, need)
                return m | n, u & v
            visit(tree)
    return tuple(tuple(poly) for poly in coeff)


@cache
def special(p, t, colors):
    """Forbid marked pairs containing the first color if the third is ordinary."""
    if colors not in (1, 2) or t < colors+2:
        raise ValueError("need colors and one free ordinary point")
    q = t**3-(2*colors-1)*(t-1)
    r, *h = [sum(c*(t-1-colors)**i for i, c in enumerate(poly))
             for poly in special_coefficients(p, colors)]
    full = p*(t-1)*t**3*((t+1)**3-t**3)
    bills = [v+full-save for v, save in zip(h, savings(p, t), strict=True)]
    bills[-1] += r-p*q*q
    return q, r, *bills


@cache
def hybrid(t):
    """Remove (2,2) throughout and (2,3),(3,2) on ordinary third digits."""
    if t < 4:
        raise ValueError("need two marks and a free ordinary point")
    q = t**3-3*t+2
    r, *h = [sum(c*(t-3)**i for i, c in enumerate(poly))
             for poly in special_coefficients(14, 2, hybrid=True)]
    full = 14*(t-1)*t**3*((t+1)**3-t**3)
    forward = [v+full-save for v, save in zip(h, savings(14, t), strict=True)]
    # Order the three slots so the shared one has the most expensive forward map.
    left, right, test = sorted(forward, reverse=True)
    return q, r, left, right, test+r-14*q*q


@cache
def rectangular(p, t):
    """Delete one pair on the free indices and four on the inner index."""
    if t < 4:
        raise ValueError("need two marks and one free ordinary point")
    q, inner = t**3-t, t**3-4*t
    r, *h = [sum(c*(t-3)**i for i, c in enumerate(poly))
             for poly in special_coefficients(p, 2, rectangular=True)]
    full = p*(t-1)*t**3*((t+1)**3-t**3)
    bills = [v+full-save for v, save in zip(h, savings(p, t), strict=True)]
    bills[-1] += r-p*q*q
    return q, inner, r, *bills


def check():
    if rectangular(14, 10) != (990, 960, 2318592958, 4549782776, 4554291149, 6892115120):
        raise ArithmeticError("rectangular charges at digit length ten")
    for p in (12, 14):
        if special_coefficients(p, 0) != EXPECTED[p]:
            raise ArithmeticError("unmarked support")
        for colors, t in ((1, 9), (2, 10)):
            print(p, colors, special(p, t, colors))
    if special(12, 10, 2)[1] != 2298753833 or special(14, 9, 1)[1] != 980585425:
        raise ArithmeticError("unexpected special occupancy")


if __name__ == "__main__":
    check()
