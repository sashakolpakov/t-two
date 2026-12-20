"""Coefficientwise lower bounds over all binary sum trees of the 12-row support."""
from functools import cache, reduce
from operator import and_

import numpy as np

from projected_grid import GRIDS, prove

P = 12
N = 1 << P


def patterns():
    """A word over two excluded values and the ordinary class, in each coordinate."""
    rows, _, centers = GRIDS[P]
    words = np.indices((3,)*9).reshape(9, -1)
    d = np.zeros((3, words.shape[1]), dtype=np.int64)
    for j in range(9):
        partners = [s for s, c in enumerate(centers) if not c >> j & 1]
        for letter, s in enumerate(partners):
            d[s] |= (words[j] == letter).astype(np.int64) << j
    masks = [sum((1 << i)*((d[s] & ~row[s]) == 0) for i, row in enumerate(rows))
             for s in range(3)]
    keep = np.logical_and.reduce(masks)
    return [m[keep] for m in masks], np.bitwise_or.reduce(d)[keep], (words[:,keep] == 2).sum(axis=0)


def lower_bound(s, alive, special, degree):
    """Return ten independent minima. The supplied tree must attain all ten."""
    rows = GRIDS[P][0]

    @cache
    def occupied(omit):
        # Fill omitted positions with ordinary values, then disregard their
        # multiplicity. Count patterns by the exact set of surviving leaves.
        use = (special & omit) == 0
        frequencies = np.zeros((N, 10), dtype=np.int64)
        np.add.at(frequencies, (alive[use], degree[use]-omit.bit_count()), 1)
        # Subset sums. The complement of S indexes the patterns missing S.
        for j in range(P):
            pair = frequencies.reshape((-1, 2, 1 << j, 10))
            pair[:,1,:] += pair[:,0,:]
        return frequencies[-1] - frequencies[::-1]

    # Each of the eleven joins contributes at most 3**9 patterns, so
    # all counts and intermediate sums fit easily in signed 64-bit integers.
    dp = np.zeros((N, 10), dtype=np.int64)
    inspected = 0
    for S in range(1, N):
        if S.bit_count() == 1:
            continue
        omit = reduce(and_, (row[s] for j, row in enumerate(rows) if S >> j & 1))
        lengths = occupied(omit)
        # Put the least significant leaf of S on the right to avoid duplicates.
        rest = S ^ (S & -S)
        a = rest
        left = []
        while a:
            left.append(a)
            a = (a-1) & rest
        inspected += len(left)
        A = np.asarray(left)
        B = S ^ A
        dp[S] = (dp[A]+dp[B]+lengths[A]+lengths[B]).min(axis=0)-lengths[S]

    if inspected != (3**P-2*2**P+1)//2:
        raise ArithmeticError("incomplete split enumeration")
    return tuple(map(int, dp[-1])), inspected


def verify():
    expected = prove(P)
    masks, special, degree = patterns()
    if tuple(np.bincount(degree, minlength=10)) != expected[0]:
        raise ArithmeticError("grid polynomial mismatch")
    for s, alive in enumerate(masks):
        lower, count = lower_bound(s, alive, special, degree)
        if lower != expected[1+s]:
            raise ArithmeticError(f"tree {s} does not attain every coefficient minimum")
        print(f"slot {s}, {count} unordered splits, all minima attained {lower}")


if __name__ == "__main__":
    verify()
