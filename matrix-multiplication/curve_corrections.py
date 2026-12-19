"""Compile identities from two four-point orbits on an elliptic quartic."""
import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, product
from math import prod

import catalogue
from orbit_match import load_outer, orbit_relations
from reductions import projective
from shared_leaves import build, verify
from square_orientation import basis_relations


def translate(point, axis):
    x, y, z, w = point
    if axis == 0:
        return y, x, -w, -z
    return z, -w, x, -y


def orbit(point):
    s = translate(point, 0)
    t = translate(point, 1)
    st = translate(t, 0)
    if st != translate(s, 1):
        raise ValueError("the two translations failed to commute")
    return [point, s, t, st]


def section_rank(points, degree):
    monomials = list(combinations_with_replacement(range(4), degree))
    rows = ({m: prod(point[i] for i in m) for m in monomials} for point in points)
    expressions = basis_relations(enumerate(rows))
    return len({j for row in expressions.values() for j in row})


def check_curve():
    first = orbit((1, 0, 0, 0))
    second = orbit((1, 1, 1, 1))
    points = first + second
    if len({projective(point)[0] for point in points}) != 8:
        raise ValueError("orbits overlap")
    for x, y, z, w in points:
        if any((x*y-z*w, x*z-y*w, x*w-y*z)):
            raise ValueError("point outside the three quadrics")
    for i, j in product(range(4), repeat=2):
        if sum(p[i]*p[j] for p in second) != 4*sum(p[i]*p[j] for p in first):
            raise ValueError("quadratic section identity failed")
    if [section_rank(points, m) for m in (1, 2, 3, 4)] != [4, 7, 8, 8]:
        raise ValueError("unexpected section ranks on the registered orbits")
    if section_rank(first + first, 2) != 4:
        raise ValueError("repeating the same orbit changed its quadratic rank")
    # Reduce the moved-origin example in Z[v]/(4v^2+3v-4) at v=8 mod 23.
    # A nonzero minor after reduction also has nonzero determinant in Q(v).
    prime, v = 23, 8
    if (4*v*v + 3*v - 4) % prime:
        raise ValueError("invalid specialization for the moved origin")
    rows = []
    for x, y, z, w in orbit((1, 2*v, v, 2)):
        if (x*y-z*w) % prime or (x*z-y*w+2*(x*w-y*z)) % prime:
            raise ValueError("moved orbit left the curve")
        rows.append([x*w-y*z, x*y+z*w, x*z+y*w, x*w+y*z])
    # These four quadrics vanish on the axes. A pivot in each column
    # raises the combined quadratic rank from four to eight.
    for j in range(4):
        pivot = next((i for i in range(j, 4) if rows[i][j] % prime), None)
        if pivot is None:
            raise ValueError("moved-orbit minor vanished")
        rows[pivot], rows[j] = rows[j], rows[pivot]
        inverse = pow(rows[j][j], -1, prime)
        for i in range(j+1, 4):
            ratio = rows[i][j] * inverse % prime
            rows[i] = [(a-ratio*b) % prime for a, b in zip(rows[i], rows[j])]


def correction_gate(form, d, k, i, j):
    """Global gate for Y[i,j]*Y[j,i], in the builder's normalized frame."""
    n = d*k
    def right_entry(a, b):
        return tuple((n*n + (k*(p//d)+a)*n + k*(p%d)+b, value)
                     for p, value in enumerate(form) if value)
    return tuple(sorted((right_entry(i, j), right_entry(j, i))))


def compile_orbits(terms, d, k, relations):
    gates, outputs, _, _ = build(terms, d, k, transpose_terms=())
    indices = {gate: i for i, gate in enumerate(gates)}
    frequency = Counter(i for relation in relations for i in relation)
    rules = {}
    for relation in relations:
        # Use a point that no other recovered section needs to discard.
        pivot = next((t for t in sorted(relation, reverse=True) if frequency[t] == 1), None)
        if pivot is None:
            raise ValueError("overlapping orbits need joint elimination")
        normalized = {t: projective(terms[t][1])[0] for t in relation}
        for i, j in combinations(range(k), 2):
            numbers = {t: indices[correction_gate(form, d, k, i, j)]
                       for t, form in normalized.items()}
            rules[numbers[pivot]] = {numbers[t]: -Fraction(weight, relation[pivot])
                                     for t, weight in relation.items() if t != pivot}
    if any(t in rules for row in rules.values() for t in row):
        raise ValueError("a correction depends on a discarded gate")
    kept = [i for i in range(len(gates)) if i not in rules]
    new_index = {old: i for i, old in enumerate(kept)}
    new_outputs = []
    for row in outputs:
        result = Counter()
        for t, coeff in row.items():
            if t in rules:
                for other, multiplier in rules[t].items():
                    result[new_index[other]] += coeff*multiplier
            else:
                result[new_index[t]] += coeff
        new_outputs.append({t: c for t, c in result.items() if c})
    return [gates[i] for i in kept], new_outputs, len(gates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outer", type=int, choices=(3, *catalogue.CATALOGUE))
    parser.add_argument("inner", type=int)
    args = parser.parse_args()
    if args.inner < 2:
        parser.error("inner size must be at least two")
    check_curve()
    terms = load_outer(args.outer)
    catalogue.verify(args.outer, terms)
    relations = orbit_relations(terms)
    gates, outputs, initial = compile_orbits(terms, args.outer, args.inner, relations)
    n = args.outer*args.inner
    verify(n, gates, outputs)
    print(f"{n}x{n}: {len(relations)} pairs of translation orbits, {initial} -> {len(gates)} "
          f"scalar products. Verified all {n*n} output polynomials.")
