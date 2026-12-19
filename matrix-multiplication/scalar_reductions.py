"""Can a small subset of commutative gates be shortened, leaving the rest fixed?

The residual output tensor is sum_t w_t ⊗ q_t, with output column w_t and
product quadratic q_t. If the q_t are independent, its output flattening
has rank equal to that of the chosen w_t. Each replacement product supplies
at most one flattening dimension and at most two Hessian ranks in every
linear combination of the outputs. All ranks here apply over C.
"""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations

from commutative import scheme, verify


def sparse_rank(rows):
    """Row elimination over Q, storing only nonzero entries."""
    pivots = {}
    for source in rows:
        row = {i: Fraction(v) for i, v in source.items() if v}
        while row:
            col = min(row)
            coeff = row[col]
            if col not in pivots:
                pivots[col] = {i: v / coeff for i, v in row.items()}
                break
            for i, v in pivots[col].items():
                entry = row.get(i, 0) - coeff * v
                if entry:
                    row[i] = entry
                else:
                    row.pop(i, None)
    return len(pivots)


def expansion(gate):
    left, right = gate
    result = Counter()
    for i, a in enumerate(left):
        if a:
            for j, b in enumerate(right):
                if b:
                    result[min(i, j), max(i, j)] += a*b
    return result


def binary_independent(masks):
    """Full rank modulo two certifies full column rank over Q and C."""
    pivots = {}
    for row in masks:
        while row:
            k = row.bit_length()
            if k not in pivots:
                pivots[k] = row
                break
            row ^= pivots[k]
        else:
            return False
    return True


def contraction_weights(columns):
    """Contract across all outputs, then try individual coordinates and pairs."""
    indices = sorted(set().union(*columns))
    for degree in (0, 1, 2):
        yield tuple(sum((i+1)**degree * v for i, v in col.items()) for col in columns)
    rows = sorted({tuple(col.get(i, 0) for col in columns) for i in indices})
    weights = set(rows)
    for a, b in combinations(rows, 2):
        for sign in (1, -1):
            weights.add(tuple(x + sign*y for x, y in zip(a, b)))
    yield from sorted(w for w in weights if any(w))


def hessian_rank(quadratics, weights):
    hessian = {}
    for quadratic, w in zip(quadratics, weights):
        if w:
            for (i, j), coeff in quadratic.items():
                hessian.setdefault(i, Counter())[j] += w * coeff
                hessian.setdefault(j, Counter())[i] += w * coeff
    return sparse_rank(hessian.values())


def row_pair_quartets(n, columns):
    """Identify two corrections, their mixed product and the corresponding shared product."""
    by_support = {frozenset(col): index for index, col in enumerate(columns)}
    quartets = set()
    for j, k in combinations(range(n), 2):
        shared = by_support[frozenset(i*n+c for i in range(n) for c in (j, k))]
        for i in range(n):
            a, b = i*n+j, i*n+k
            indices = (by_support[frozenset([a])], by_support[frozenset([b])],
                       by_support[frozenset([a, b])], shared)
            quartets.add(tuple(sorted(indices)))
    return quartets


def search(n, subset_sizes=(2, 3)):
    gates, outputs = scheme(n)
    verify(n, gates, outputs)
    quadratics = [expansion(gate) for gate in gates]
    rank = sparse_rank(quadratics)
    if rank != len(gates):
        raise ValueError("Gate quadratics are dependent; column ranks alone are insufficient.")
    cols = [{i: out[t] for i, out in enumerate(outputs) if out.get(t)}
            for t in range(len(gates))]
    masks = [sum(1 << i for i, v in col.items() if v % 2) for col in cols]
    print(f"n={n}: {rank} independent gate quadratics")
    for size in subset_sizes:
        flat = 0
        hessian = Counter()
        survivors = []
        for choice in combinations(range(len(gates)), size):
            if binary_independent(masks[t] for t in choice):
                flat += 1
                continue
            columns = [cols[t] for t in choice]
            if sparse_rank(columns) == size:
                flat += 1
                continue
            selected = [quadratics[t] for t in choice]
            for weights in contraction_weights(columns):
                rank = hessian_rank(selected, weights)
                if rank > 2*(size-1):
                    hessian[rank] += 1
                    break
            else:
                survivors.append(choice)
        total = flat + sum(hessian.values()) + len(survivors)
        print(f"  {size} gates, {total} choices: {flat} excluded by flattening, "
              f"{sum(hessian.values())} excluded by Hessians {dict(hessian)}, "
              f"{len(survivors)} survivors")
        if survivors:
            print(f"    First surviving gate indices: {survivors[0]}")
        if size == 4 and n >= 3:
            expected = row_pair_quartets(n, cols)
            if set(survivors) == expected:
                print(f"    All {len(expected)} remaining sets are exactly the row-pair quartets"
                      " excluded in local-obstruction.md.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes", type=int, nargs="*", metavar="N")
    parser.add_argument("--gates", type=int, choices=(2, 3, 4), nargs="+", default=(2, 3),
                        help="number of original gates selected for replacement")
    args = parser.parse_args()
    for n in args.sizes or (3, 4, 5):
        search(n, args.gates)
