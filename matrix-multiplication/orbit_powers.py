"""Execute tensor powers of the 48-term scheme with globally shared corrections.

Matrices are flat row-major lists of integers or fractions. Only products of
two input-dependent scalars are charged. The program verifies the outer
tensor, the inner circuit, and its square interpolation map over Q first.
"""
import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
from math import lcm, prod
from random import Random

import catalogue
import commutative
from orbit_match import orbit_relations
from reductions import projective
from shared_leaves import compact
from square_orientation import basis_relations, square


def sparse(form):
    return tuple((i, compact(c)) for i, c in enumerate(form) if c)


def dot(form, values):
    return sum(c * values[i] for i, c in form)


def combine(form, vectors):
    """Apply a fixed linear form to same-sized vectors."""
    weights = [c for _, c in form]
    columns = zip(*(vectors[i] for i, _ in form))
    return [sum(c*x for c, x in zip(weights, column)) for column in columns]


def outer_program():
    terms = catalogue.load_scheme(4)
    right = []
    normalized = []
    for left, raw, output in terms:
        form, scale = projective(raw)
        right.append(form)
        normalized.append((left, form, tuple(scale * c for c in output)))
    catalogue.verify(4, normalized)

    # A small absolute pivot makes reconstruction integral for the pinned data.
    reconstruct = {i: ((i, 1),) for i in range(len(terms))}
    pivots = set()
    used = set()
    for relation in orbit_relations(terms):
        if len(relation) != 8 or used.intersection(relation):
            raise ValueError("expected disjoint eight-line orbits")
        used.update(relation)
        pivot = min(relation, key=lambda i: (abs(relation[i]), i))
        pivots.add(pivot)
        reconstruct[pivot] = tuple((i, compact(-c / relation[pivot]))
                                   for i, c in relation.items() if i != pivot)

    basis = [i for i in range(len(terms)) if i not in pivots]
    independent = basis_relations((i, square(right[i])) for i in basis)
    if len(basis) != 46 or any(independent[i] != {i: 1} for i in basis):
        raise ValueError("expected 46 independent square matrices")
    # Check every ordered coefficient of the actual map used in the executor.
    for t, expression in reconstruct.items():
        for p, q in product(range(16), repeat=2):
            lifted = sum(c * right[b][p] * right[b][q] for b, c in expression)
            if lifted != right[t][p] * right[t][q]:
                raise ValueError(f"incorrect square reconstruction at {(t,p,q)}")

    scale = lcm(*(x.denominator for _, _, w in normalized for x in w))
    # tr(ABC) stores the weight for output block (i,j) at C[j,i].
    weights = [sparse([int(scale*w[4*j+i]) for _, _, w in normalized])
               for i in range(4) for j in range(4)]
    return ([sparse(u) for u, _, _ in normalized], [sparse(v) for v in right],
            weights, scale, basis, reconstruct)


def inner_program(k):
    gates, outputs = commutative.scheme(k)
    commutative.verify(k, gates, outputs)
    pure, remaining = [], []
    for g, (left, right) in enumerate(gates):
        lf, rf = sparse(left), sparse(right)
        if all(i >= k*k for i, _ in lf + rf):
            (p, a), = lf
            (q, b), = rf
            if a != 1 or b != 1:
                raise ValueError("unexpected coefficient on a pure-B gate")
            pure.append((g, p-k*k, q-k*k))
        else:
            kind = "row correction" if len(lf) == 1 else "mixed pair"
            remaining.append((g, kind, lf, rf))
    return len(gates), outputs, pure, remaining


def leaf_inputs(matrix, forms, levels, k):
    nodes = [matrix]
    for level in reversed(range(levels)):
        block = 4**level * k
        width = 4 * block
        next_nodes = []
        for node in nodes:
            tiles = [[node[(r*block+i)*width + c*block+j]
                      for i in range(block) for j in range(block)]
                     for r in range(4) for c in range(4)]
            next_nodes.extend(combine(form, tiles) for form in forms)
        nodes = next_nodes
    return nodes


def assemble(nodes, weights, levels, k):
    """Undo successive block decompositions with the scaled output weights."""
    for level in range(levels):
        block = 4**level * k
        parents = []
        for start in range(0, len(nodes), 48):
            children = nodes[start:start+48]
            tiles = [combine(form, children) for form in weights]
            parents.append([tiles[4*r+c][i*block+j]
                            for r in range(4) for i in range(block)
                            for c in range(4) for j in range(block)])
        nodes = parents
    result, = nodes
    return result


def multiply(a, b, levels, k, outer, inner):
    """Return the exact product and the executed input-dependent gate counts."""
    n = 4**levels * k
    if len(a) != n*n or len(b) != n*n:
        raise ValueError(f"expected two flat {n} by {n} matrices")
    left, right, weights, scale, basis, reconstruct = outer
    gate_count, outputs, pure, remaining = inner
    xs = leaf_inputs(a, left, levels, k)
    ys = leaf_inputs(b, right, levels, k)
    counts = Counter()

    def gate(kind, x, y):
        counts[kind] += 1
        return x * y

    paths = list(product(range(48), repeat=levels))
    leaf_index = {path: i for i, path in enumerate(paths)}
    samples = {}
    for path in product(basis, repeat=levels):
        y = ys[leaf_index[path]]
        samples[path] = [gate("pure basis", y[p], y[q]) for _, p, q in pure]

    nodes = []
    for path, x, y in zip(paths, xs, ys):
        if path in samples:
            corrections = samples[path]
        else:
            # The square of a tensor product of right forms is the tensor
            # product of their squares, after regrouping the coefficient legs.
            corrections = [0] * len(pure)
            for factors in product(*(reconstruct[t] for t in path)):
                source = tuple(index for index, _ in factors)
                coefficient = prod(c for _, c in factors)
                for j, value in enumerate(samples[source]):
                    corrections[j] += coefficient * value
        values = [0] * gate_count
        for (g, _, _), value in zip(pure, corrections):
            values[g] = value
        entries = x + y
        for g, kind, lf, rf in remaining:
            values[g] = gate(kind, dot(lf, entries), dot(rf, entries))
        nodes.append([dot(row.items(), values) for row in outputs])

    scaled = assemble(nodes, weights, levels, k)
    divisor = scale**levels
    return [compact(Fraction(x, divisor)) for x in scaled], counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", type=int, choices=(1, 2), default=2)
    parser.add_argument("--inner", type=int, default=4)
    args = parser.parse_args()
    if args.inner < 2:
        parser.error("inner size must be at least two")
    k, levels = args.inner, args.levels
    outer, inner = outer_program(), inner_program(k)
    n = 4**levels * k
    rng = Random(261219)
    a, b = ([rng.choice((-7, -5, -3, -1, 2, 4, 6)) for _ in range(n*n)]
            for _ in range(2))
    result, counts = multiply(a, b, levels, k, outer, inner)
    for i, j in product(range(n), repeat=2):
        target = sum(a[n*i+t]*b[n*t+j] for t in range(n))
        if result[n*i+j] != target:
            raise ArithmeticError(f"incorrect output at {(i,j)}")
    pairs = k*(k-1)//2
    expected = {"row correction": 48**levels * k*k,
                "mixed pair": 48**levels * k*pairs,
                "pure basis": 46**levels * pairs}
    if counts != expected:
        raise ArithmeticError(f"incorrect gate counts: {counts}")
    print(f"{n}x{n}: {sum(counts.values()):,} scalar products. "
          f"Row corrections {counts['row correction']:,}, "
          f"mixed pairs {counts['mixed pair']:,}, pure basis {counts['pure basis']:,}.")
    print(f"Outer tensor, right-square relations and inner circuit verified over Q; "
          f"all {n*n:,} dense integer fixture outputs match.")


if __name__ == "__main__":
    main()
