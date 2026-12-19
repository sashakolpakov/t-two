"""Exact tests for shortening a subset of the 3-by-3 scalar formula by one gate."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations, product
from math import comb

from commutative import scheme, verify
from scalar_reductions import contraction_weights, expansion, hessian_rank, sparse_rank


def row_reduce(rows, width):
    """Return an RREF basis and its ordered pivot columns."""
    matrix = [list(map(Fraction, row)) for row in rows]
    pivots = []
    for col in range(width):
        k = len(pivots)
        i = next((i for i in range(k, len(matrix)) if matrix[i][col]), None)
        if i is None:
            continue
        matrix[k], matrix[i] = matrix[i], matrix[k]
        matrix[k] = [v / matrix[k][col] for v in matrix[k]]
        for i, row in enumerate(matrix):
            if i != k and row[col]:
                matrix[i] = [v - row[col]*x for v, x in zip(row, matrix[k])]
        pivots.append(col)
    return matrix[:len(pivots)], pivots


def kernel(rows, width):
    basis, pivots = row_reduce(rows, width)
    for i in sorted(set(range(width)) - set(pivots)):
        v = [0] * width
        v[i] = 1
        for p, row in zip(pivots, basis):
            v[p] = -row[i]
        yield v


def gate_actions(gates, columns):
    """Independent row and column relabelings preserve the displayed square circuit."""
    index = {tuple(col.items()): i for i, col in enumerate(columns)}
    for rows, cols in product(permutations(range(3)), repeat=2):
        mapping = []
        for column in columns:
            image = tuple(sorted((3 * rows[i//3] + cols[i%3], x) for i, x in column.items()))
            mapping.append(index[image])
        # A -> P A Q^T and B -> Q B Q^T sends A B -> P A B Q^T.
        variables = [3*rows[i//3] + cols[i%3] for i in range(9)]
        variables.extend(9 + 3*cols[i//3] + cols[i%3] for i in range(9))
        inverse = sorted(range(18), key=variables.__getitem__)
        for i, target in enumerate(mapping):
            image = [tuple(form[j] for j in inverse) for form in gates[i]]
            if sorted(image) != sorted(gates[target]):
                raise ValueError("permutation failed to preserve source factors")
        yield mapping


def low_rank_span_bound(gates, selected, equations, max_products):
    """Bound the dimension spanned by sums of at most max_products products in W.

    The equations cut out W in the selected independent quadratic coordinates.
    On a support of k nonzero coefficients, let s be the dimension of the
    span of the 2k linear factors. Sylvester's inequality applied twice
    to H = F D F^T gives rank(H) >= 2s - 2k, since D is invertible.
    A sum of m products has Hessian rank <= 2m. Sum the coordinate subspaces of W
    corresponding to every support compatible with that rank.
    """
    possible = []
    for k in range(1, len(selected)+1):
        for active in combinations(range(len(selected)), k):
            subsystem = [[row[i] for i in active] for row in equations]
            vectors = list(kernel(subsystem, k))
            if not vectors or any(all(v[i] == 0 for v in vectors) for i in range(k)):
                continue
            factors = [part for i in active for part in gates[selected[i]]]
            _, pivots = row_reduce(factors, len(factors[0]))
            if len(pivots) > k + max_products:
                continue
            for v in vectors:
                possible.append(dict(zip(active, v)))
    return sparse_rank(possible)


def exterior_obstruction(polynomials, coordinates, budget):
    """Flatten the symmetric Hessian tensor using exterior powers on its outputs.

    A single gate with output w and factors l,m gives the tensor map
    (w wedge -) ⊗ (l m^T + m l^T). Its rank is at most twice the
    rank of wedging by a vector. Ranks add subadditively.
    """
    d = len(coordinates)
    slices = []
    for row in coordinates:
        entries = Counter()
        for coeff, quadratic in zip(row, polynomials):
            if coeff:
                for (i, j), v in quadratic.items():
                    entries[i,j] += coeff*v
                    entries[j,i] += coeff*v
        slices.append(entries)
    for p in range(1, (d-1)//2+1):
        columns = {}
        for subset in combinations(range(d), p):
            for slot, entries in enumerate(slices):
                if slot in subset:
                    continue
                target = tuple(sorted((*subset, slot)))
                sign = (-1)**sum(i < slot for i in subset)
                for (i,j), value in entries.items():
                    columns.setdefault((subset,i), Counter())[target,j] += sign*value
        if sparse_rank(columns.values()) > 2 * budget * comb(d-1, p):
            return True
    return False


def search(size):
    gates, outputs = scheme(3)
    verify(3, gates, outputs)
    polys = list(map(expansion, gates))
    if sparse_rank(polys) != len(gates):
        raise ValueError("dependent source quadratics invalidate the coordinate model")
    cols = [{i: out[t] for i, out in enumerate(outputs) if out.get(t)}
            for t in range(len(gates))]
    actions = list(gate_actions(gates, cols))
    seen = set()
    counts = Counter()
    for choice in combinations(range(len(gates)), size):
        if choice in seen:
            continue
        orbit = {tuple(sorted(action[t] for t in choice)) for action in actions}
        seen.update(orbit)
        columns = [cols[t] for t in choice]
        selected_polys = [polys[t] for t in choice]
        dim = sparse_rank(columns)
        if dim == size:
            reason = 'output rank'
        elif any(hessian_rank(selected_polys, w) > 2 * (size-1)
                 for w in contraction_weights(columns)):
            reason = 'Hessian rank'
        else:
            coordinates = [[col.get(i, 0) for col in columns] for i in range(9)]
            eq = list(kernel(coordinates, size))
            # In a space generated by r product quadratics a d-dimensional
            # subspace has an echelon basis supported on <= r-d+1 products
            # per row. Here a successful replacement would have r <= size-1.
            prod = low_rank_span_bound(gates, choice, eq, size - dim)
            if prod < dim:
                reason = 'low-rank span'
            elif exterior_obstruction(selected_polys, list(kernel(eq, size)), size - 1):
                reason = 'exterior rank'
            else:
                print(f'Open orbit {choice} (size {len(orbit)}, residual dimension {dim}, low-rank span <= {prod})')
                reason = 'open'
        counts[reason] += len(orbit)
    if sum(counts.values()) != comb(len(gates), size):
        raise ValueError("orbit totals differ from the number of gate subsets")
    print(dict(counts), "total", sum(counts.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", type=int, choices=(5, 6, 7), nargs="?", default=5)
    search(parser.parse_args().size)
