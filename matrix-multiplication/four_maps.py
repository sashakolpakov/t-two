"""A rational linear circuit for the rebased rank-48 order-four tensor.

Extract proportional pairs in each slot. Then choose representatives
of each rank-one term to reuse already paid scalings. Verify the maps
symbolically and reconstruct the complete multiplication tensor.
"""
import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations, product

import catalogue
from tile_basis import sparse_outer
from weighted_lita import Tape

SHARED = 344
REWEIGHTED = 328


def share(slot):
    """An internal wire i,j,f stands for wire i plus f times wire j."""
    rows = [{i: Fraction(v) for i, v in enumerate(row) if v} for row in slot]
    gates = []
    while True:
        hist = Counter()
        for row in rows:
            for i, j in combinations(row, 2):
                hist[i, j, row[j]/row[i]] += 1
        if not hist:
            break
        key = max(hist, key=lambda k: (hist[k], abs(k[2]) == 1))
        if hist[key] < 2:
            break
        i, j, f = key
        for row in rows:
            if i in row and row.get(j) == f*row[i]:
                row[16+len(gates)] = row.pop(i)
                del row[j]
        gates.append(key)
    return rows, gates


def scales(rows):
    return [(s, j, abs(f)) for s, row in enumerate(rows)
            for j, f in row.items() if abs(f) != 1]


def reweight(plans):
    """Make only strict reductions in the number of distinct scaled wires."""
    terms = list(zip(*(rows for rows, _ in plans), strict=True))
    uses = Counter((s, j, abs(f)) for s, (_, gates) in enumerate(plans)
                   for _, j, f in gates if abs(f) != 1)
    for rows in terms:
        uses.update(scales(rows))
    changes = 0
    while True:
        before = len(uses)
        for rows in terms:
            best = len(uses)
            take = rows
            uses -= Counter(scales(rows))
            choices = [{Fraction(1)} for _ in rows]
            for s, row in enumerate(rows):
                for j, f in row.items():
                    choices[s].add(1/abs(f))
                    choices[s].update(x/abs(f) for h, k, x in uses if h == s and k == j)
            for a, b in combinations(range(3), 2):
                for u, v in product(sorted(choices[a]), sorted(choices[b])):
                    weights = [1/(u*v)]*3
                    weights[a], weights[b] = u, v
                    new = tuple({j: c*f for j, c in row.items()}
                                for row, f in zip(rows, weights, strict=True))
                    price = len(uses)+sum(k not in uses for k in scales(new))
                    if price < best:
                        best, take = price, new
            if take is not rows:
                changes += 1
                for row, change in zip(rows, take, strict=True):
                    row.update(change)
            uses.update(scales(rows))
            if len(uses) != best:
                raise ArithmeticError("inconsistent wire count")
        if len(uses) == before:
            return changes


def circuit(rows, gates):
    tape = Tape(16)
    wires = list(range(1, 17))
    cache = {}

    def scaled(i, x):
        key = (i, abs(x))
        if key not in cache:
            cache[key] = tape.scale(wires[i], abs(x))
        return cache[key] if x > 0 else -cache[key]

    for i, j, f in gates:
        wires.append(tape.add(wires[i], scaled(j, f)))
    tape.outputs = [tape.total(scaled(i, f) for i, f in row.items()) for row in rows]
    return tape


def check(plans, source, expected):
    tapes = [circuit(*plan) for plan in plans]
    counts = [(len(t.gates)-t.scales, t.scales) for t in tapes]
    if sum(map(sum, counts))+48-16 != expected:
        raise ArithmeticError("wrong linear charge")
    slots = []
    for tape in tapes:
        columns = [tape.apply([int(i == j) for j in range(16)]) for i in range(16)]
        slots.append(list(zip(*columns, strict=True)))
    actual = list(zip(*slots, strict=True))
    if len(actual) != 48:
        raise ArithmeticError("wrong number of terms")
    for old, new in zip(source, actual, strict=True):
        scale = 1
        for a, b in zip(old, new, strict=True):
            k = next(i for i, v in enumerate(a) if v)
            ratio = Fraction(b[k], a[k])
            if any(x*ratio != y for x, y in zip(a, b, strict=True)):
                raise ArithmeticError("different factor direction")
            scale *= ratio
        if scale != 1:
            raise ArithmeticError("different term")
    catalogue.verify(4, actual)
    for i in range(48):
        if tuple(tapes[2].transpose([int(i == j) for j in range(48)])) != actual[i][2]:
            raise ArithmeticError("incorrect output transpose")
    print(expected, "linear operations, forward sums and scales", counts,
          "plus 32 sums for transposition. All 4096 coefficients agree.")


def verify(source=None):
    tensor = sparse_outer(catalogue.load_scheme(4, source))
    slots = list(zip(*tensor, strict=True))
    counts = [(sum(bool(x) for row in slot for x in row)-48,
               sum(abs(x) != 1 for row in slot for x in row if x)) for slot in slots]
    if counts != [(168, 76), (152, 58), (152, 62)]:
        raise ArithmeticError("unexpected reference")
    plans = [share(slot) for slot in slots]
    check(plans, tensor, SHARED)
    print(reweight(plans), "strictly improving term changes")
    check(plans, tensor, REWEIGHTED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="local copy of the pinned 4x4x4_tensor.mpl.bz2")
    verify(parser.parse_args().source)
