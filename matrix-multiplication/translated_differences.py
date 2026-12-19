"""Grochow–Moore's simplex circuit in the cardinal-section difference basis."""

from collections import Counter
from itertools import permutations, product

from check import add_product, trace_tensor


def simplex_terms(n):
    """Yield three sparse linear forms per term of tr(ABC), indexed row-major."""
    if n < 1:
        raise ValueError("matrix size must be positive")
    trace = {n * a + a: 1 for a in range(n)}
    yield trace, trace, trace

    # Basis b_a = e_a - e_n, with a = 0,...,n-1.
    # lambda_i(b_a) = delta_ia - delta_in. The a-coordinate of
    # q_j - q_i = e_j - e_i is delta_ja - delta_ia.
    points = range(n + 1)
    forms = {}
    for i, j in permutations(points, 2):
        form = {}
        for a, b in product(range(n), repeat=2):
            coefficient = ((a == i) - (i == n)) * ((b == j) - (b == i))
            if coefficient:
                form[n * a + b] = coefficient
        forms[i, j] = form

    for i, j, k in permutations(points, 3):
        yield forms[i, j], forms[j, k], forms[k, i]


def multiply(left, right):
    """Apply the bilinear circuit to two square matrices of the same size."""
    n = len(left)
    if len(right) != n or any(len(row) != n for matrix in (left, right) for row in matrix):
        raise ValueError("expected two square matrices of the same size")
    result = [[0] * n for _ in range(n)]
    for first, second, third in simplex_terms(n):
        a = sum(weight * left[p // n][p % n] for p, weight in first.items())
        b = sum(weight * right[p // n][p % n] for p, weight in second.items())
        value = a * b
        for p, weight in third.items():
            # The coefficient of C_ji in tr(ABC) contributes to (AB)_ij.
            result[p % n][p // n] += weight * value
    return result


def verify(n):
    actual = Counter()
    count = 0
    for term in simplex_terms(n):
        add_product(actual, term)
        count += 1
    if count != n**3 - n + 1:
        raise ValueError(f"unexpected gate count {count}")
    target = trace_tensor(n)
    for key in product(range(n**2), repeat=3):
        if actual[key] != target[key]:
            raise ValueError(f"coefficient {key}: got {actual[key]}, expected {target[key]}")
    return count


if __name__ == "__main__":
    for size in range(2, 6):
        print(f"n={size}: {verify(size)} products, all {size**6} coefficients agree")
