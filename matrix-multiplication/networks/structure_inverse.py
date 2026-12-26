"""Recover a weighted tripartite graph from a rational trilinear tensor.

factor_graph() assumes split rational semisimple quotients. recover() assumes
a coordinate-pattern product up to independent rational changes of basis.
Both take slot dimensions and sparse tensor coefficients. See structure.md.
"""
from dataclasses import dataclass
from functools import cache
from itertools import combinations, product
from math import comb, gcd, isqrt, prod

import sympy as sp


def nonempty_subsets(items):
    for count in range(1, len(items)+1):
        yield from combinations(items, count)


@dataclass(frozen=True)
class FactorGraph:
    """Vertex weights and real multiplicities for the three incident slot pairs."""
    sizes: tuple
    multiplicities: tuple
    # Dimensions of the three kernels before passing to the concise tensor.
    inactive: tuple

    @property
    def maximal_factor(self):
        """Largest simultaneous rectangular matrix factor."""
        return tuple(gcd(*group) for group in self.sizes)

    @property
    def uniform_sides(self):
        return tuple(sp.divisors(gcd(*self.maximal_factor)))


@dataclass(frozen=True)
class Structure(FactorGraph):
    """A pattern product, with each active edge of multiplicity one."""

    @property
    def edges(self):
        return tuple(frozenset(layer) for layer in self.multiplicities)

    @property
    def dimensions(self):
        return tuple(map(sum, self.sizes))

    @property
    def triangles(self):
        left, right, output = self.edges
        return {(i, h, j) for i, h in left for k, j in right
                if h == k and (j, i) in output}

    @property
    def paths(self):
        return sum(prod(group[index] for group, index in zip(self.sizes, tri))
                   for tri in self.triangles)

    @property
    def largest_square(self):
        """Largest coordinate cube. Exact enumeration, intended for small quotients."""
        rows, inner, cols = self.sizes
        left, right, output = self.edges
        best = 0
        for mids in nonempty_subsets(range(len(inner))):
            width = sum(inner[h] for h in mids)
            if width <= best:
                continue
            available = [i for i in range(len(rows)) if all((i, h) in left for h in mids)]
            targets = [j for j in range(len(cols)) if all((h, j) in right for h in mids)]
            for chosen in nonempty_subsets(available):
                depth = sum(cols[j] for j in targets if all((j, i) in output for i in chosen))
                best = max(best, min(width, sum(rows[i] for i in chosen), depth))
        return best

    def scalar_paths(self):
        """Choose consecutive labels within each recovered vertex class."""
        groups = []
        for layer in self.sizes:
            blocks = []
            start = 0
            for size in layer:
                blocks.append(range(start, start + size))
                start += size
            groups.append(blocks)
        for triangle in sorted(self.triangles):
            yield from product(*(layer[i] for layer, i in zip(groups, triangle)))


def select_tiles(structure, costs):
    """Minimize additive cost over path-disjoint square tiles on small graphs.

    costs maps sides >= 2 to tile prices in units of one classical path.
    Return (price, tiles). A tile is a triple of equal-size index subsets.
    All uncovered paths run singly. Equal costs favor singles over a new tile.
    """
    paths = frozenset(structure.scalar_paths())
    candidates = []
    for side, price in sorted(costs.items(), reverse=True):
        if not isinstance(side, int) or side < 2 or price < 0:
            raise ValueError('Expected square sides >= 2 and nonnegative costs')
        if price >= side**3 or side > min(structure.dimensions):
            continue
        choices = [combinations(range(n), side) for n in structure.dimensions]
        for tile in product(*choices):
            covered = frozenset(product(*tile))
            if covered <= paths:
                candidates.append((tile, covered, side**3-price))

    @cache
    def pack(available):
        if not available:
            return 0, ()
        # Branch on a candidate, removing every conflict when it is used.
        i, *rest = available
        tile, covered, gain = candidates[i]
        compatible = tuple(j for j in rest if covered.isdisjoint(candidates[j][1]))
        saving, chosen = pack(compatible)
        alternative, skipped = pack(tuple(rest))
        if saving + gain > alternative:
            return saving + gain, (tile,) + chosen
        return alternative, skipped

    saving, tiles = pack(tuple(range(len(candidates))))
    return len(paths) - saving, tiles


def transfer_basis(shape, coefficients, layer):
    """Solve T(..., P x, ...) = T(..., Q y, ...) in the two incident slots."""
    nxt = layer
    prev = (layer - 1) % 3
    d, e = shape[nxt], shape[prev]
    rows = {}
    entries = {}
    for index, value in coefficients.items():
        i, j, k = index[nxt], index[prev], index[(layer + 1) % 3]
        for x in range(d):
            row = rows.setdefault((x, j, k), len(rows))
            entries[row, d*i+x] = value
        for y in range(e):
            row = rows.setdefault((i, y, k), len(rows))
            entries[row, d*d+e*j+y] = -value
    system = sp.SparseMatrix(len(rows), d*d+e*e, entries)
    basis = system.to_DM().nullspace().to_Matrix()
    return [(sp.SparseMatrix(d, d, list(row[:d*d])),
             sp.SparseMatrix(e, e, list(row[d*d:]))) for row in basis.tolist()]


def combination(matrices, weights):
    value = sp.SparseMatrix.zeros(*matrices[0].shape)
    for matrix, weight in zip(matrices, weights, strict=True):
        if weight:
            value += weight * matrix
    return value


def trace_pairing(left, right):
    """Matrix of traces tr(XY), using only the nonzero coefficients."""
    n = left[0].rows
    rows = {(i, n*r+c): val for i, matrix in enumerate(left)
            for (r, c), val in matrix.todok().items()}
    columns = {(n*c+r, j): val for j, matrix in enumerate(right)
               for (r, c), val in matrix.todok().items()}
    return (sp.SparseMatrix(len(left), n*n, rows)
            * sp.SparseMatrix(n*n, len(right), columns))


def central_directions(matrices):
    """Basis for the center modulo the kernel of the trace pairing."""
    if len(matrices) == 1:
        return sp.eye(1)
    gram = trace_pairing(matrices, matrices)
    # A functional on the trace quotient is central iff it kills commutators.
    brackets = [x*y - y*x for x, y in combinations(matrices, 2)]
    equations = trace_pairing(brackets, matrices)
    center = sp.Matrix.hstack(*equations.nullspace())
    _, independent = (gram * center).rref()
    return center[:, list(independent)]


def classes(basis):
    """Lift central indicators by polynomial interpolation on a separating element."""
    outgoing, incoming = zip(*basis)
    center = central_directions(outgoing)
    count = center.cols
    # Any collision is the root of a nonzero polynomial of degree < count.
    for t in range(1 + (count-1)*comb(count, 2)):
        weights = center * sp.Matrix([t**i for i in range(count)])
        x = combination(outgoing, weights)
        poly = x.charpoly().as_poly().sqf_part()
        if poly.degree() == count:
            break
    else:
        raise ValueError('Could not separate the central classes')
    values = sorted(poly.ground_roots())
    if len(values) != count:
        raise ValueError('Expected split rational classes')
    y = combination(incoming, weights)

    def indicator(operator, value):
        identity = sp.eye(operator.rows)
        result = identity
        for other in values:
            if other != value:
                result = result * (operator - other*identity) / (value-other)
        return result

    for value in values:
        first = indicator(x, value)
        second = indicator(y, value)
        rank = trace_pairing([first*a for a in outgoing], outgoing).rank()
        size = isqrt(rank)
        if not size or size*size != rank:
            raise ValueError('Expected a full matrix algebra on this class')
        yield size, first, second


def compress(shape, coefficients):
    """Choose a complement to each kernel by retaining independent slices."""
    if len(shape) != 3 or min(shape) < 1 or not coefficients:
        raise ValueError('Expected a nonzero three-factor tensor')
    selected = []
    for slot, n in enumerate(shape):
        cols = {}
        data = {}
        for idx, val in coefficients.items():
            if len(idx) != 3 or not 0 <= idx[slot] < n:
                raise ValueError('Invalid tensor index')
            others = idx[:slot] + idx[slot+1:]
            data[idx[slot], cols.setdefault(others, len(cols))] = val
        _, pivots = sp.SparseMatrix(n, len(cols), data).T.rref()
        if not pivots:
            raise ValueError('Expected a nonzero tensor')
        selected.append({i: k for k, i in enumerate(pivots)})
    compressed = {}
    for index, value in coefficients.items():
        if value and all(i in lookup for i, lookup in zip(index, selected)):
            compressed[tuple(lookup[i] for i, lookup in zip(index, selected))] = value
    return tuple(map(len, selected)), compressed


def factor_graph(shape, coefficients):
    """Compute pairwise incidence for a tensor with split rational quotients."""
    original_shape = shape
    shape, coefficients = compress(shape, coefficients)
    inactive = tuple(m - n for m, n in zip(original_shape, shape))
    layers = [list(classes(transfer_basis(shape, coefficients, k))) for k in range(3)]
    sizes = tuple(tuple(group[0] for group in layer) for layer in layers)
    multiplicities = []
    for k, layer in enumerate(layers):
        connections = {}
        for i, (di, outgoing, _) in enumerate(layer):
            for j, (dj, _, incoming) in enumerate(layers[(k+1) % 3]):
                weight = (outgoing * incoming).trace()
                count = weight / (di*dj)
                if not count.is_integer or count < 0:
                    raise ValueError('Inconsistent multiplicity in a recovered edge')
                if count:
                    connections[i, j] = int(count)
        multiplicities.append(connections)
    return FactorGraph(sizes, tuple(multiplicities), inactive)


def recover(shape, coefficients):
    """Recover the canonical mask quotient up to a permutation of each layer."""
    graph = factor_graph(shape, coefficients)
    if any(m != 1 for layer in graph.multiplicities for m in layer.values()):
        raise ValueError('A pattern product requires unit edge multiplicities')
    result = Structure(graph.sizes, graph.multiplicities, graph.inactive)
    triangles = result.triangles
    for k, layer in enumerate(result.edges):
        projected = {(tri[k], tri[(k+1) % 3]) for tri in triangles}
        if projected != layer:
            raise ValueError('An edge has no incident triangle')
        neighborhoods = set()
        for vertex in range(len(result.sizes[k])):
            link = frozenset((tri[k-1], tri[(k+1) % 3]) for tri in triangles
                             if tri[k] == vertex)
            if not link or link in neighborhoods:
                raise ValueError('Expected distinct nonempty links in the quotient')
            neighborhoods.add(link)
    return result
