"""Prune the tensor products of one-label sections before joining rows.

A signature (x, y) records sum points and exceptional digit points.
Each of the other active axes stands for any of t-1 ordinary digits.
The mask of transformed axes determines exactly which signatures can
feed a retained grid output. See live-fibres.md.
"""
from collections import Counter
from functools import cache

from batch_linear import ROWS as CENTERED, schedule
from centered import bits
from projected_grid import GRIDS
from section_arithmetic import cost
from section_total import batch_counts
from weighted_sections import ROWS, masks

FULL = 511


def subsets(mask):
    part = mask
    while True:
        yield part
        if not part:
            break
        part = (part-1) & mask


@cache
def shadows(p):
    return tuple(map(frozenset, masks(ROWS[p])))


def terminal(p, row, s):
    """All addresses in this leaf which extend to a retained point."""
    active = FULL ^ row[s]
    axes = GRIDS[p][2][s] if p in GRIDS else active
    a, b = (s+1) % 3, (s+2) % 3
    left, right = shadows(p)[a], shadows(p)[b]
    live = set()
    for x in subsets(axes):
        for y in subsets(active ^ x):
            # Sum exceptions exclude the other active slot. The exceptional
            # digit excludes the omitted slot. Omitted axes can be ordinary.
            if ((x & row[b]) | (y & row[a])) in left and (
                    (x & row[a]) | (y & row[b])) in right:
                live.add((x, y))
    return axes, live


def undo(live, bit):
    """A digit output reads one wire. A sum reads all digit wires."""
    need = set()
    for x, y in live:
        if x & bit:
            need.add((x ^ bit, y | bit))
            need.add((x ^ bit, y))
        else:
            need.add((x, y))
    return need


def transitions(p, row, s):
    """Return live sum counts in increasing powers of t-1 for every step."""
    axes, final = terminal(p, row, s)
    states = {axes: final}
    hist = {}
    for done in subsets(axes):
        if done != axes:
            rest = axes ^ done
            bit = rest & -rest
            states[done] = undo(states[done | bit], bit)
        for j in bits(done):
            sums = [0]*6
            for x, y in states[done]:
                if x >> j & 1:
                    sums[6-(x | y).bit_count()] += 1
            hist[done, j] = tuple(sums)
    if states[0] != {(0, y) for y in subsets(FULL ^ row[s])}:
        raise ArithmeticError("missing input digits")
    return axes, hist


def value(poly, t):
    z = 0
    for a in reversed(poly):
        z = z*(t-1)+a
    return z


def plan(axes, hist, t):
    """Minimize the number of needed sums over orders of the active axes."""
    best = {0: (0, ())}
    for mask in reversed(list(subsets(axes))[:-1]):
        best[mask] = min((prev+value(hist[mask,j],t), path+(j,))
                         for j in bits(mask)
                         for prev, path in [best[mask ^ (1 << j)]])
    return best[axes]


def chain(hist, order):
    mask = 0
    total = [0]*6
    for j in order:
        mask |= 1 << j
        for k, v in enumerate(hist[mask,j]):
            total[k] += v
    return tuple(total)


@cache
def polynomials(p, at=8):
    """Select at eight for t >= 5. The weighted grids change order at four."""
    result = []
    for s in range(3):
        sums = [0]*6
        for row in ROWS[p]:
            axes, hist = transitions(p, row, s)
            _, order = plan(axes, hist, at)
            for k, v in enumerate(chain(hist, order)):
                sums[k] += v
        result.append(tuple(sums))
    return tuple(result)


@cache
def savings(p, t):
    """Count only removed additions. Keep every original odd-grid scaling."""
    count = (t+1)**6-t**6 if p not in GRIDS else t**3*((t+1)**3-t**3)
    polys = polynomials(p, 4 if t == 4 and p not in GRIDS else 8)
    gain = tuple((t-1)*(p*count-value(poly, t)) for poly in polys)
    if min(gain) <= 0:
        raise ArithmeticError("no live projection saving")
    return gain


@cache
def revised(p, t):
    r, l, m, z = cost(p, t)
    a, b, c = savings(p, t)
    return r, l-a, m-b, z-c


@cache
def correction_count():
    """Group equal powers of -(t+1) on the same output leaf."""
    trees, _ = schedule()
    occ = Counter((w, d.bit_count()) for d in trees if d
                  for _, _, w in CENTERED if w & d == d)
    return sum(occ.values())-len(occ)


@cache
def compact(method, t):
    p, r, a = batch_counts(method, t)
    saved = (correction_count()*(t+1)**6 if method == "centered"
             else sum(savings(method, t)))
    if not 0 < saved < a:
        raise ArithmeticError("map charge")
    return p, r, a-saved
