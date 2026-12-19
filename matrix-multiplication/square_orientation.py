"""Orient outer tensor terms to share linearly dependent scalar corrections."""
import argparse
from collections import deque
from fractions import Fraction
from itertools import combinations_with_replacement

import catalogue


def add_scaled(target, row, weight):
    for j, value in row.items():
        new = target.get(j, 0) + weight * value
        if new:
            target[j] = new
        else:
            target.pop(j, None)


class RowBasis:
    """Sparse rational echelon basis with expressions in the original rows."""

    def __init__(self):
        self.pivots = {}

    def reduce(self, row):
        residual = row.copy()
        expression = {}
        while residual:
            p = min(residual)
            if p not in self.pivots:
                break
            pivot, coefficients = self.pivots[p]
            weight = residual[p]
            add_scaled(residual, pivot, -weight)
            add_scaled(expression, coefficients, weight)
        return residual, expression

    def insert(self, index, residual, expression):
        p = min(residual)
        scale = Fraction(1, residual[p])
        coefficients = {index: scale}
        add_scaled(coefficients, expression, -scale)
        self.pivots[p] = ({j: scale*x for j, x in residual.items()}, coefficients)


def basis_relations(indexed_rows):
    """Express all rows in an independent subset chosen in input order."""
    basis = RowBasis()
    relations = {}
    for i, row in indexed_rows:
        residual, expression = basis.reduce(row)
        if residual:
            basis.insert(i, residual, expression)
            relations[i] = {i: 1}
        else:
            relations[i] = expression
    return relations


def square(form):
    """Independent entries of vv^T, indexed by pairs of block positions."""
    entries = [(i, v) for i, v in enumerate(form) if v]
    return {(i, j): a*b for (i, a), (j, b) in combinations_with_replacement(entries, 2)}


def common_basis(left, right):
    """Return a common independent set and a partition certifying its optimality."""
    values = range(len(left))
    common = set()
    while True:
        bases = [RowBasis(), RowBasis()]
        for i in sorted(common):
            for basis, side in zip(bases, (left, right)):
                tail, expr = basis.reduce(side[i])
                if not tail:
                    raise ValueError("invalid independent-set certificate")
                basis.insert(i, tail, expr)
        # Finish one-element augmentations before building the exchange graph.
        for i in values:
            if i in common:
                continue
            ltail, lexpr = bases[0].reduce(left[i])
            if ltail:
                rtail, rexpr = bases[1].reduce(right[i])
                if rtail:
                    bases[0].insert(i, ltail, lexpr)
                    bases[1].insert(i, rtail, rexpr)
                    common.add(i)

        successors = {i: [] for i in values}
        parent = {}
        sinks = set()
        for i in values:
            if i in common:
                continue
            for side, basis, is_left in zip((left, right), bases, (True, False)):
                residual, coefficients = basis.reduce(side[i])
                if residual:
                    if is_left:
                        parent[i] = None
                    else:
                        sinks.add(i)
                elif is_left:
                    for j in coefficients:
                        successors[j].append(i)
                else:
                    successors[i].extend(coefficients)

        queue = deque(parent)
        while queue:
            i = queue.popleft()
            if i in sinks:
                while i is not None:
                    common.symmetric_difference_update([i])
                    i = parent[i]
                break
            for j in successors[i]:
                if j not in parent:
                    parent[j] = i
                    queue.append(j)
        else:
            # The complement of the reachable set pays for left squares.
            # The reachable set pays for right squares.
            return common, set(values).difference(parent)


def partition(outer):
    left = [square(t[0]) for t in outer]
    right = [square(t[1]) for t in outer]
    independent, transpose = common_basis(left, right)
    cost = 0
    for side, chosen in ((left, transpose), (right, set(range(len(outer))) - transpose)):
        rel = basis_relations((i, side[i]) for i in sorted(chosen))
        cost += len({p for coeffs in rel.values() for p in coeffs})
    if cost != len(independent):
        raise ValueError("partition rank and common-independent lower bound disagree")
    return cost, transpose


def best_rotation(outer):
    candidates = []
    for shift in range(3):
        rotated = [t[shift:] + t[:shift] for t in outer]
        cost, transpose = partition(rotated)
        candidates.append((cost, shift, transpose, rotated))
    return min(candidates, key=lambda item: (item[0], item[1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outer", type=int, choices=tuple(catalogue.CATALOGUE))
    parser.add_argument("inner", type=int)
    parser.add_argument("--flips", action="store_true", help="use the four stored size-5 shears")
    parser.add_argument("--tile-basis", action="store_true", help="use the sparse size-4 block formula")
    args = parser.parse_args()
    if args.inner < 2 or (args.flips and args.outer != 5):
        parser.error("inner size must be at least two and --flips requires outer size five")
    if args.tile_basis and args.outer != 4:
        parser.error("--tile-basis requires outer size four")
    from shared_leaves import build, compress_pure, verify, replay_flips, FIVE_FLIPS

    terms = catalogue.load_scheme(args.outer)
    if args.flips:
        terms = replay_flips(terms, FIVE_FLIPS)
    if args.tile_basis:
        from tile_basis import sparse_outer
        terms = sparse_outer(terms)
    cost, shift, transposed, rotated = best_rotation(terms)
    catalogue.verify(args.outer, rotated)
    gates, outputs, _, _ = build(rotated, args.outer, args.inner, transpose_terms=transposed)
    n = args.outer * args.inner
    gates, outputs = compress_pure(gates, outputs, n)
    pairs = args.inner*(args.inner-1)//2
    expected = len(terms) * (args.inner**2 + args.inner*pairs) + cost*pairs
    if len(gates) > expected:
        raise ValueError("compiled gate count exceeds the certified construction")
    verify(n, gates, outputs)
    print(f"{n}x{n}: {len(gates)} scalar products. Verified all {n*n} output polynomials.")
    print(f"Outer rotation {shift}, {cost} independent correction products per inner pair.")
