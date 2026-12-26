"""Exact checks for two-orbit-residuals.md. Run with python3 -B."""
from collections import Counter
from itertools import combinations, product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check import (CUBES, ORBITS, add_product, coordinate_form, flattening,
                   rational_rank, trace_tensor)


def orbit_terms(label):
    a, b, c = map(coordinate_form, ORBITS[label])
    return [(a, b, c), (b, c, a), (c, a, b)]


def expansion(terms):
    tensor = Counter()
    for term in terms:
        add_product(tensor, term)
    return tensor


def koszul_rank(tensor):
    # Contract the first mode against three fixed vectors. Each simple
    # tensor contributes a skew 3-by-3 matrix times a rank-one matrix.
    slices = [
        [[sum((i + 1)**d * tensor[i, j, k] for i in range(9))
          for k in range(9)] for j in range(9)]
        for d in (2, 3, 4)
    ]
    pattern = ((0, 3, -2), (-3, 0, 1), (2, -1, 0))
    rows = []
    for blocks in pattern:
        for j in range(9):
            row = []
            for code in blocks:
                if code == 0:
                    row.extend([0] * 9)
                else:
                    sign = 1 if code > 0 else -1
                    row.extend(sign * x for x in slices[abs(code) - 1][j])
            rows.append(row)
    return rational_rank(rows)


def vector(form):
    return [form.get(i, 0) for i in range(9)]


def proportional_pairs(terms, slot):
    vectors = [vector(term[slot]) for term in terms]
    return [pair for pair in combinations(range(len(terms)), 2)
            if rational_rank([vectors[i] for i in pair]) == 1]


def check_residuals(cubes):
    # Local term indices in the disjoint-pair certificates are zero based.
    singular = {
        (62, 64): ((3, 6), (2, 5)),
        (63, 64): ((3, 5), (2, 7)),
        (64, 66): ((4, 5), (3, 7)),
    }
    exterior = {(62, 67): 15, (63, 65): 16, (63, 68): 16,
                (65, 66): 16, (65, 68): 16, (66, 68): 16}
    counts = Counter()
    for pair in combinations(sorted(ORBITS), 2):
        terms = cubes + orbit_terms(pair[0]) + orbit_terms(pair[1])
        tensor = expansion(terms)
        flat = rational_rank(flattening(tensor, 9))
        if pair in singular:
            assert flat == 7
            second, third = singular[pair]
            assert proportional_pairs(terms, 1) == [second]
            assert proportional_pairs(terms, 2) == [third]
            assert set(second).isdisjoint(third)
            method = "singular slices"
            print(pair, method, second, third)
        elif pair in exterior:
            rank = koszul_rank(tensor)
            assert rank == exterior[pair] and rank > 14
            method = "exterior flattening"
            print(pair, method, rank)
        else:
            assert flat == 8
            method = "ordinary flattening"
        counts[method] += 1
    assert counts == {"ordinary flattening": 12, "exterior flattening": 6,
                      "singular slices": 3}
    print("All 21 residuals have exact rank eight.")


def check_incidence(terms):
    forms = [vector(term[1]) for term in terms]
    contracted = [forms[i] for i in (2, 3, 6, 7, 10, 11, 16)]
    assert rational_rank(contracted) == 7

    def project(v):
        return v[0], v[2] + v[8]

    assert all(project(v) == (0, 0) for v in contracted)
    points = [project(forms[i]) for i in (0, 1, 5, 18)]
    assert points == [(0, 1), (1, 0), (-1, -1), (-1, -2)]
    assert all(x*v != y*u for (x, y), (u, v) in combinations(points, 2))
    print("Four nonparallel directions in a rank-two minor:", points)


def check_right_support(terms):
    # The input forms have coefficients in {-1,0,1}. Normalize each
    # projective representative to have first nonzero coefficient +1.
    ray_ids = {}
    for i, term in enumerate(terms):
        v = vector(term[1])
        sign = next(x for x in v if x)
        ray_ids.setdefault(tuple(sign * x for x in v), i)
    assert len(ray_ids) == 20
    probes = [
        ((-1, 0, 0, 0, 0, -1, 0, 0, 0), {1, 3, 5, 15, 20}, 2),
        ((0, -1, 0, 1, -1, 1, 1, -1, 0), {0, 6, 10, 11, 17, 18, 19}, 3),
    ]
    seen = set()
    bound = len(ray_ids)
    for probe, expected, rank in probes:
        active = {i for ray, i in ray_ids.items()
                  if sum(b * x for b, x in zip(probe, ray))}
        assert active == expected and seen.isdisjoint(active)
        seen.update(active)
        assert rational_rank([probe[i:i+3] for i in (0, 3, 6)]) == rank
        bound += 3 * rank - len(active)
        print("Active right rays:", sorted(active), "operator rank:", 3 * rank)
    assert bound == len(terms) == 23
    print("Minimum using exactly these 20 right rays:", bound)


if __name__ == "__main__":
    cubes = [(coordinate_form(form),) * 3 for form in CUBES]
    terms = cubes + [term for label in sorted(ORBITS) for term in orbit_terms(label)]
    actual = expansion(terms)
    target = trace_tensor(3)
    assert all(actual[key] == target[key] for key in product(range(9), repeat=3))
    check_residuals(cubes)
    check_incidence(terms)
    check_right_support(terms)
