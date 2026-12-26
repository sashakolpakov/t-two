"""Recover a rational free-potential graph from an unordered list of measurement vectors."""
import argparse
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
from random import Random


def add_scaled(result, vector, factor):
    for key, value in vector.items():
        total = result.get(key, 0) + factor * value
        if total:
            result[key] = total
        else:
            result.pop(key, None)


def basis_coordinates(vectors):
    """Express each vector in an independent subset of the original vectors."""
    basis, coordinates, pivots = [], [], {}
    for vector in vectors:
        rest = vector.copy()
        coeff = {}
        while rest:
            key = min(rest)
            value = rest[key]
            if key not in pivots:
                index = len(basis)
                basis.append(vector)
                pivot = {i: x/value for i, x in rest.items()}
                expression = {i: -x/value for i, x in coeff.items()}
                expression[index] = 1/value
                pivots[key] = pivot, expression
                coeff = {index: Fraction(1)}
                break
            pivot, expression = pivots[key]
            add_scaled(rest, pivot, -value)
            add_scaled(coeff, expression, value)
        coordinates.append(coeff)
    return basis, coordinates


def components(rank, coordinates):
    neighbors = [set() for _ in range(rank)]
    for coeff in coordinates:
        first = next(iter(coeff))
        for i in coeff:
            neighbors[first].add(i)
            neighbors[i].add(first)
    unseen = set(range(rank))
    while unseen:
        group = set()
        pending = [min(unseen)]
        while pending:
            i = pending.pop()
            if i in unseen:
                unseen.remove(i)
                group.add(i)
                pending.extend(neighbors[i])
        yield sorted(group)


def trees(indices, supports):
    """Grow trees in breadth-first order, keeping partial paths connected."""
    def extend(tree, unused):
        if not unused:
            yield tuple(tree)
            return
        new_vertex = len(tree) + 1
        last_index, last_parent, _ = tree[-1]
        for parent in range(last_parent, new_vertex):
            for index in sorted(unused):
                if len(tree) > 1 and parent == last_parent and index < last_index:
                    continue
                tree.append((index, parent, new_vertex))
                remaining = unused - {index}
                paths = tree_paths(tree)
                if all(not (support - remaining) or support - remaining in paths
                       for support in supports):
                    yield from extend(tree, remaining)
                tree.pop()
    yield from extend([(indices[0], 0, 1)], set(indices[1:]))


def tree_paths(tree):
    adjacency = [[] for _ in range(len(tree) + 1)]
    for index, start, end in tree:
        adjacency[start].append((end, index, 1))
        adjacency[end].append((start, index, -1))
    paths = {}
    for start in range(len(adjacency)):
        pending = [(start, -1, {})]
        while pending:
            end, previous, signs = pending.pop()
            if end > start:
                paths[frozenset(signs)] = start, end, signs
            for dest, index, sign in adjacency[end]:
                if dest != previous:
                    pending.append((dest, end, {**signs, index: sign}))
    return paths


def fit_component(indices, columns):
    # Two simple paths in a tree share a (possibly empty) connected path.
    # Their coefficients on the intersection therefore have a constant ratio.
    distinct = {}
    for _, coeff in columns:
        support = frozenset(coeff)
        for other in distinct.values():
            if len({coeff[i] / other[i] for i in support & other.keys()}) > 1:
                return None
        distinct[support] = coeff
    for tree in trees(indices, distinct):
        paths = tree_paths(tree)
        ratios = {i: [] for i in indices}
        for _, coeff in columns:
            _, _, signs = paths[frozenset(coeff)]
            first = next(iter(coeff))
            for i in coeff.keys() - {first}:
                ratio = coeff[i]*signs[i] / (coeff[first]*signs[first])
                ratios[first].append((i, ratio))
                ratios[i].append((first, 1/ratio))
        scales = {indices[0]: Fraction(1)}
        pending = [indices[0]]
        while pending:
            i = pending.pop()
            for other, factor in ratios[i]:
                if other not in scales:
                    scales[other] = factor * scales[i]
                    pending.append(other)
        if all(scales[j] == factor * scales[i] for i in indices for j, factor in ratios[i]):
            return tree, paths, scales
    return None


@dataclass
class MeasurementGraph:
    # Each edge (u,v,s) represents the original input row s*(P_v-P_u).
    potentials: list
    edges: list
    component_ranks: list


def recover_graph(rows):
    """Return exact vertex potentials and scaled edges, or None after exhaustive rejection."""
    if not rows:
        return MeasurementGraph([()], [], [])
    dimension = len(rows[0])
    if any(len(row) != dimension for row in rows):
        raise ValueError("Measurement vectors need a common ambient dimension")
    vectors = [{i: Fraction(x) for i, x in enumerate(row) if Fraction(x)} for row in rows]
    if any(not v for v in vectors):
        raise ValueError("A projective measurement vector must be nonzero")
    basis, coordinates = basis_coordinates(vectors)
    potentials = [{}]
    edges = [None] * len(rows)
    ranks = []
    for group in components(len(basis), coordinates):
        group_set = set(group)
        columns = [(j, c) for j, c in enumerate(coordinates) if next(iter(c)) in group_set]
        solution = fit_component(group, columns)
        if solution is None:
            return None
        tree, paths, scales = solution
        ranks.append(len(group))
        vertex = {0: 0}
        for i, start, end in tree:
            p = potentials[vertex[start]].copy()
            add_scaled(p, basis[i], scales[i])
            vertex[end] = len(potentials)
            potentials.append(p)
        for j, coeff in columns:
            start, end, signs = paths[frozenset(coeff)]
            first = next(iter(coeff))
            scale = coeff[first] / (signs[first]*scales[first])
            edges[j] = (vertex[start], vertex[end], scale)
    # Replay in the original ambient coordinates, independently of the path coefficients.
    for vector, (start, end, scale) in zip(vectors, edges):
        rebuilt = {}
        add_scaled(rebuilt, potentials[end], scale)
        add_scaled(rebuilt, potentials[start], -scale)
        assert rebuilt == vector
    assert len(potentials) == len(basis) + 1
    dense = [tuple(p.get(i, 0) for i in range(dimension)) for p in potentials]
    return MeasurementGraph(dense, edges, ranks)


def check_examples():
    from order_three_cubature import PAIRS, TRACE, edge
    from order_three_dictionary import MEASUREMENTS, coordinate_form
    from structured_cubes import gates
    rng = Random(29031)
    tested = 0
    maximum = 0
    for n in range(2, 10):
        for upper in (False, True):
            circuit = list(gates(n, upper))
            for slot in range(3):
                # A common invertible shear, then a permutation of ambient coordinates.
                dim = n*n
                permutation = list(range(dim))
                rng.shuffle(permutation)
                rows = []
                for gate in circuit:
                    vector = [0] * dim
                    weight = rng.choice((-7, -3, 2, 5))
                    for (i, j), value in gate[slot].items():
                        k = n*i+j
                        vector[permutation[k]] += weight*value
                        if k+1 < dim:
                            vector[permutation[k+1]] += 2*weight*value
                    rows.append(vector)
                rng.shuffle(rows)
                graph = recover_graph(rows)
                assert graph is not None
                maximum = max(maximum, max(graph.component_ranks))
                tested += 1
    assert maximum == 4
    local = [list(gate[1].get(divmod(i, 2), 0) for i in range(4))
             for gate in gates(2)]
    graph = recover_graph(local)
    assert graph is not None and len(graph.potentials) == 5
    local_edges = {frozenset((u, v)) for u, v, _ in graph.edges}
    triangles = []
    for vertices in combinations(range(5), 3):
        edges = {frozenset(e) for e in combinations(vertices, 2)}
        if edges <= local_edges:
            triangles.append(edges)
    assert len(triangles) == 3 and len(set.intersection(*triangles)) == 1
    # Four projectively distinct points of a line violate the scale-ratio test.
    assert recover_graph([(1, 0), (0, 1), (1, 1), (1, 2)]) is None
    tetrahedral = [TRACE] + [edge(i, j) for i, j in PAIRS]
    tetra_graph = recover_graph(tetrahedral)
    assert tetra_graph is not None and len(tetra_graph.potentials) == 10
    directions = [coordinate_form(text) for text in MEASUREMENTS]
    assert recover_graph([[form.get(i, 0) for i in range(9)] for form in directions]) is None
    print(f"Recovered all {tested} scrambled slot graphs. Largest component rank {maximum}.")
    print("Recovered the three triangles sharing one edge from the seven local right rays.")
    print("Rejected four nonparallel directions in rank two.")
    print("Recovered the tetrahedral measurements and rejected the 23-product directions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?",
                        help="JSON array of vectors with integer or quoted rational entries")
    args = parser.parse_args()
    if args.input is None:
        check_examples()
    else:
        graph = recover_graph(json.loads(args.input.read_text(), parse_float=Fraction))
        result = None if graph is None else vars(graph)
        print(json.dumps(result, default=str))
