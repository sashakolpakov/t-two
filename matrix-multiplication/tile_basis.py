"""Change the three block-index bases of tr(ABC) to shorten the 48-product sums.

For one vertex of the trace triangle choose S = I + t E_ij. Multiply the
factor on its right by S^{-1} on the left and the preceding factor by S
on the right. These transformations implement compatible substitutions in
A, B and C, preserve tr(ABC), and have rational inverses.
"""
import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations
from math import lcm

import catalogue


def scaled_tensor(outer):
    """Clear denominators in each slot for the integer row/column operations."""
    scales = [lcm(*(x.denominator for term in outer for x in term[s])) for s in range(3)]
    slots = [[[int(scales[s]*x) for x in term[s]] for term in outer] for s in range(3)]
    return slots, scales


def support(slots):
    return tuple(sum(sum(bool(x) for x in factor) for factor in slot) for slot in slots)


def moves(slots):
    """List every single shear that saves entries, evaluating all cancellation ratios."""
    for s in range(3):
        for i, j in permutations(range(4), 2):
            counts = Counter()
            for left, prev in zip(slots[s], slots[s-1]):
                for k in range(4):
                    source = left[4*j+k]
                    if source:
                        counts[Fraction(left[4*i+k],source)] += 1
                    source = prev[4*k+i]
                    if source:
                        counts[Fraction(-prev[4*k+j],source)] += 1
            zeros = counts.pop(0, 0)
            for t, matched in counts.items():
                if matched > zeros:
                    yield matched-zeros, (s,i,j,t)


def apply(slots, move):
    s,i,j,t = move
    # Store rational values only when needed by the chosen shear.
    if t.denominator == 1:
        t = t.numerator
    for left, prev in zip(slots[s], slots[s-1]):
        for k in range(4):
            left[4*i+k] -= t*left[4*j+k]
            prev[4*k+j] += t*prev[4*k+i]


# Each move acts on the current tensor. Slot and index numbers are zero-based.
SHEARS = (
    (0, 3, 1, 1), (0, 2, 0, -1), (0, 1, 0, 1), (0, 0, 2, Fraction(1,2)),
    (2, 2, 1, -1), (2, 3, 0, 1), (2, 3, 2, -1), (1, 1, 0, -1),
    (1, 3, 2, 1), (1, 1, 3, 1), (2, 1, 0, -1), (1, 3, 1, Fraction(-1,2)),
    (0, 2, 3, -1), (0, 2, 1, -1),
)


def normalize(term):
    """Scale three factors with product one to maximize unit magnitudes.

    A nonzero coefficient becomes a unit on a line in the two-dimensional
    space of log-magnitudes. A maximum occurs at an intersection of two
    different line directions. Enumerating choices in any two slots suffices.
    """
    magnitudes = [Counter(abs(x) for x in vector if x) for vector in term]
    best = -1
    for i, j in combinations(range(3), 2):
        k = 3 - i - j
        for a, count_a in magnitudes[i].items():
            for b, count_b in magnitudes[j].items():
                units = count_a + count_b + magnitudes[k].get(Fraction(1, a*b), 0)
                if units > best:
                    best = units
                    scales = [1,1,1]
                    scales[i], scales[j], scales[k] = Fraction(1,a), Fraction(1,b), a*b
    return tuple(tuple(w*x for x in v) for w, v in zip(scales, term))


def sparse_outer(outer):
    """Return the rebased and unit-normalized tensor in the original trace coordinates."""
    slots, scales = scaled_tensor(outer)
    for move in SHEARS:
        apply(slots, move)
    return [normalize(tuple(tuple(Fraction(x,scales[s]) for x in slots[s][k]) for s in range(3)))
            for k in range(len(outer))]


def nonunits(outer):
    return tuple(sum(abs(x) != 1 for t in outer for x in t[s] if x) for s in range(3))


def run(search=False):
    outer = catalogue.load_scheme(4)
    slots, _ = scaled_tensor(outer)
    before = support(slots)
    if search:
        path = []
        while True:
            saving, move = max(moves(slots), default=(0, None))
            if not saving:
                break
            apply(slots, move)
            path.append(move)
        print(f"greedy path: {[(s,i,j,str(t)) for s,i,j,t in path]}")
        if tuple(path) != SHEARS:
            raise ValueError("search and replay witness disagree")
    result = sparse_outer(outer)
    catalogue.verify(4, result)
    after = support(tuple(zip(*result)))
    print(f"slot supports {before} -> {after}")
    print(f"block additions {sum(before)-112} -> {sum(after)-112}; 48 block products")
    print(f"nonunit coefficients after identical termwise normalization: "
          f"{nonunits([normalize(term) for term in outer])} -> {nonunits(result)}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", action="store_true", help="recompute deterministic shear search")
    run(parser.parse_args().search)
