"""Verify the order-three dictionary inverse, optionally recovering it with SciPy."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check import coordinate_form, rational_rank, trace_tensor


# One-mode input to the inverse. There are no triples or product signs here.
MEASUREMENTS = (
    "11", "11 -21 31", "11 13", "11 13 -21 -23 31 33", "11 13 -21 31",
    "12", "12 -31 -32", "12 -32 -33", "12 13 -32 -33", "13",
    "21 -31", "21 22", "22", "22 -32", "22 23", "22 31", "22 33",
    "31", "32 33", "33",
)

# Integer entries of 60Y, stored once per nonzero cyclic orbit of indices.
DUAL_NUMERATORS = {
    (0, 0, 0): 60, (0, 0, 1): 16, (0, 0, 2): -27, (0, 0, 6): -28,
    (0, 0, 8): -16, (0, 1, 3): 54, (0, 1, 6): 5, (0, 2, 6): 44,
    (0, 6, 7): 1, (0, 8, 3): 5, (0, 8, 4): -2, (0, 8, 7): 1,
    (0, 8, 8): -4, (1, 3, 6): -1, (1, 4, 2): 6, (1, 4, 3): 54,
    (1, 4, 4): -6, (1, 4, 6): 6, (1, 5, 2): -4, (1, 5, 6): 54,
    (1, 5, 7): -6, (1, 6, 3): -22, (1, 8, 3): -10, (2, 3, 7): -15,
    (2, 6, 5): 2, (2, 6, 6): -11, (2, 7, 3): 49, (2, 7, 8): 5,
    (2, 8, 4): -1, (2, 8, 6): 48, (3, 6, 7): -1, (3, 7, 5): 6,
    (3, 7, 8): -6, (4, 4, 4): 54, (4, 4, 6): -6, (4, 4, 8): -6,
    (4, 5, 7): 54, (4, 8, 8): -3, (5, 6, 6): 6, (5, 6, 8): 6,
    (5, 7, 6): -6, (5, 7, 8): -6, (5, 8, 7): 54, (6, 7, 8): 2,
    (8, 8, 8): 33,
}


def dictionary():
    coordinates = [f"{i}{j}" for i in (1, 2, 3) for j in (1, 2, 3)]
    names = set(MEASUREMENTS).union(coordinates, {"11 22 33"})
    forms = []
    for name in names:
        entries = coordinate_form(name)
        assert entries[min(entries)] == 1
        forms.append(tuple(entries.get(i, 0) for i in range(9)))
    assert len(set(forms)) == 24
    return sorted(forms)


def verify(forms):
    target = trace_tensor(3)
    dual = {}
    for (i, j, k), value in DUAL_NUMERATORS.items():
        for key in {(i, j, k), (j, k, i), (k, i, j)}:
            assert key not in dual
            dual[key] = value
    assert sum(dual.get(key, 0) * value for key, value in target.items()) == 23 * 60
    support = [[(i, a) for i, a in enumerate(form) if a] for form in forms]
    active = {}
    active_columns = []
    actual = Counter()
    max_inactive = 0
    for triple in product(range(len(forms)), repeat=3):
        column = {(i, j, k): a*b*c for (i, a), (j, b), (k, c) in
                  product(*(support[t] for t in triple))}
        pairing = sum(dual.get(key, 0) * value for key, value in column.items())
        assert abs(pairing) <= 60
        if abs(pairing) == 60:
            sign = pairing // 60
            active[triple] = sign
            for key, value in column.items():
                actual[key] += sign * value
            active_columns.append([column.get(key, 0) for key in product(range(9), repeat=3)])
        else:
            max_inactive = max(max_inactive, abs(pairing))
    assert max_inactive == 54
    assert len(active) == rational_rank(active_columns) == 23
    assert all(actual[key] == target[key] for key in product(range(9), repeat=3))
    print("13,824 ordered columns. 23 active, rank 23. Largest inactive pairing 54/60.")
    print("All 729 coefficients agree. Unique minimum signed coefficient mass: 23.")
    return active


def published_coefficients(forms):
    # Compare only after recovery. No orbit data enter verify() or discover().
    from check import CUBES, ORBITS
    terms = [(s, s, s) for s in CUBES]
    for a, b, c in ORBITS.values():
        terms.extend(((a, b, c), (b, c, a), (c, a, b)))
    coefficients = Counter()
    for term in terms:
        triple = []
        sign = 1
        for label in term:
            entries = coordinate_form(label)
            s = entries[min(entries)]
            sign *= s
            triple.append(forms.index(tuple(s * entries.get(i, 0) for i in range(9))))
        coefficients[tuple(triple)] += sign
    return dict(coefficients)


def discover(forms):
    """Solve the uncompressed signed mass LP with only the 24 forms and T."""
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import csc_matrix, hstack, kron

    basis = csc_matrix(np.array(forms).T)
    matrix = kron(kron(basis, basis), basis, format="csc")
    n = matrix.shape[1]
    target = trace_tensor(3)
    rhs = [target[key] for key in product(range(9), repeat=3)]
    result = linprog(np.ones(2 * n), A_eq=hstack((matrix, -matrix), format="csc"),
                     b_eq=rhs, method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    signed = result.x[:n] - result.x[n:]
    rounded = np.rint(signed)
    assert np.max(np.abs(signed - rounded)) < 1e-7
    assert abs(result.fun - 23) < 1e-7
    coefficients = {key: int(value) for key, value in
                    zip(product(range(len(forms)), repeat=3), rounded) if value}
    print("LP recovery (zero-based indices in the lexicographically sorted dictionary):")
    for triple, value in coefficients.items():
        print(triple, f"{value:+d}")
    return coefficients


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discover", action="store_true",
                        help="also solve the full signed mass LP from its one-mode inputs")
    args = parser.parse_args()
    forms = dictionary()
    recovered = discover(forms) if args.discover else None
    active = verify(forms)
    assert active == published_coefficients(forms)
    print("The signs and triples recover the published cyclic formula.")
    if recovered is not None:
        assert recovered == active
        print("The numerical recovery agrees with the exact unique solution.")
