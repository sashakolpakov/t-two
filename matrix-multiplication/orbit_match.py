"""Recognize the four coordinate axes and four even-sign lines in right factors.

The search tests the fundamental circuits of the squared, projectively
distinct forms in catalogue order. Each returned relation is verified over Q.
"""

import argparse
from fractions import Fraction
from itertools import combinations

import check
from catalogue import CATALOGUE, load_scheme
from reductions import projective
from square_orientation import RowBasis, add_scaled, basis_relations, square


EVEN_LINES = {
    (1, 1, 1, 1),
    (1, 1, -1, -1),
    (1, -1, 1, -1),
    (1, -1, -1, 1),
}


def load_outer(n):
    if n != 3:
        return load_scheme(n)

    def dense(text):
        form = check.coordinate_form(text)
        return tuple(form.get(i, 0) for i in range(9))

    terms = [(dense(text),)*3 for text in check.CUBES]
    for orbit in check.ORBITS.values():
        a, b, c = map(dense, orbit)
        terms.extend(((a, b, c), (b, c, a), (c, a, b)))
    return terms


def right_forms(terms):
    """Map the first outer term index for each projective line to its form."""
    first = {}
    for index, term in enumerate(terms):
        form, scale = projective(term[1])
        if not scale:
            raise ValueError(f"zero right factor in outer term {index}")
        first.setdefault(form, index)
    return {index: form for form, index in first.items()}


def coordinates(rows, axes, others):
    """Return coordinates of the four other lines in a candidate axis basis."""
    basis = RowBasis()
    for i in axes:
        tail, coefficients = basis.reduce(rows[i])
        if not tail:
            return None
        basis.insert(i, tail, coefficients)
    points = {}
    for i in others:
        tail, coefficients = basis.reduce(rows[i])
        if tail or len(coefficients) != 4:
            return None
        points[i] = tuple(coefficients[j] for j in axes)
    return points


def match_support(support, forms):
    """Find signed square weights for an eight-line orbit in any basis."""
    if len(support) != 8:
        return None
    rows = {i: {j: x for j, x in enumerate(forms[i]) if x} for i in support}
    for axes in combinations(support, 4):
        others = [i for i in support if i not in axes]
        points = coordinates(rows, axes, others)
        if points is None:
            continue

        # In the rescaled basis d_j * axis_j the anchor has coordinates ++++.
        diagonal = points[others[0]]
        signs = set()
        weights = {}
        for i, point in points.items():
            scale = point[0] / diagonal[0]
            signs.add(tuple(x / (scale * d) for x, d in zip(point, diagonal)))
            weights[i] = Fraction(1, scale ** 2)
        if signs != EVEN_LINES:
            continue

        weights.update({i: -4 * d ** 2 for i, d in zip(axes, diagonal)})
        residual = {}
        for i, weight in weights.items():
            add_scaled(residual, square(forms[i]), weight)
        if residual:
            raise ArithmeticError("recognized signs failed the square identity")
        return weights
    return None


def orbit_relations(terms):
    """Return {representative term index: weight} for each matched circuit.

    Indices are zero-based. Weights multiply squares of right forms normalized
    by reductions.projective, including when several terms share a right line.
    """
    forms = right_forms(terms)
    relations = basis_relations((i, square(form)) for i, form in forms.items())
    matches = []
    for i, expression in relations.items():
        if i not in expression and len(expression) == 7:
            support = tuple(sorted((*expression, i)))
            weights = match_support(support, forms)
            if weights is not None:
                matches.append(weights)
    return matches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes", type=int, nargs="*", help="outer dimensions (default 3 through 8)")
    args = parser.parse_args()
    sizes = (3, *sorted(CATALOGUE))
    for n in args.sizes or sizes:
        if n not in sizes:
            parser.error(f"unsupported outer size {n}")
        terms = load_outer(n)
        relations = orbit_relations(terms)
        covered = {i for rel in relations for i in rel}
        print(f"n={n} terms={len(terms)} distinct_right={len(right_forms(terms))} "
              f"circuits={len(relations)} covered_lines={len(covered)}")
