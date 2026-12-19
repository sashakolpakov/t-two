"""Square commutative matrix multiplication with n(n²+2n−1)/2 products.

This extends the pair construction in Andreas Rosowski's Algorithm 1 to
all pairs of columns of a square matrix. It attains the square counts of
Theorems 2 and 3: https://arxiv.org/html/1904.07683

Each symbolic variable is one entry of A or B. Factor tuples use row-major
order, A first, then B. Product indices and array indices start at zero.
"""
import argparse
from collections import Counter
from itertools import combinations


def scheme(n):
    """Return (linear factor pairs, row-major output dictionaries of gate weights)."""
    if n < 1:
        raise ValueError("matrix size must be positive")
    dim = n * n
    gates = []
    outputs = [{} for _ in range(dim)]

    def linear(*positive, minus=()):
        coefficients = [0] * (2 * dim)
        for entry in positive:
            coefficients[entry] += 1
        for entry in minus:
            coefficients[entry] -= 1
        return tuple(coefficients)

    def gate(left, right):
        gates.append((left, right))
        return len(gates) - 1

    # For output ij, the correction removes the unwanted parts containing
    # A_ij from every pair (j,k), leaving A_ij B_jj and sum_{k!=j} A_ik B_kj.
    for i in range(n):
        for j in range(n):
            ij = n*i + j
            negative = [n*i + k for k in range(n) if k != j]
            negative.extend(dim + n*j + k for k in range(n) if k != j)
            correction = gate(linear(ij), linear(dim + n*j + j, minus=negative))
            outputs[ij][correction] = 1

    for j, k in combinations(range(n), 2):
        bjk, bkj = dim + n*j + k, dim + n*k + j
        shared = gate(linear(bjk), linear(bkj))
        for i in range(n):
            ij, ik = n*i + j, n*i + k
            mixed = gate(linear(ij, bkj), linear(ik, bjk))
            for entry in (ij, ik):
                outputs[entry][mixed] = 1
                outputs[entry][shared] = -1
    return gates, outputs


def verify(n, gates, outputs):
    """Expand the circuit in the integer polynomial ring on 2n² variables."""
    dim = n * n
    expected_count = n * (dim + 2*n - 1) // 2
    distinct = {tuple(sorted(pair)) for pair in gates}
    used = {index for output in outputs for index, weight in output.items() if weight}
    if len(gates) != expected_count or len(distinct) != expected_count:
        raise ValueError("unexpected count of distinct multiplication gates")
    if used != set(range(len(gates))) or len(outputs) != dim:
        raise ValueError("incorrect output count or gate references")

    # Keys are unordered pairs of variables, including equal indices for squares.
    expansions = []
    for left, right in gates:
        if len(left) != 2*dim or len(right) != 2*dim:
            raise ValueError("incorrect linear factor dimension")
        polynomial = Counter()
        left_terms = [(i, x) for i, x in enumerate(left) if x]
        right_terms = [(j, y) for j, y in enumerate(right) if y]
        for i, x in left_terms:
            for j, y in right_terms:
                polynomial[min(i,j), max(i,j)] += x*y
        expansions.append(polynomial)

    for entry, output in enumerate(outputs):
        i, j = divmod(entry, n)
        polynomial = Counter()
        for index, weight in output.items():
            for monomial, value in expansions[index].items():
                polynomial[monomial] += weight * value
        expected = {(n*i+k, dim+n*k+j): 1 for k in range(n)}
        if {key: value for key, value in polynomial.items() if value} != expected:
            raise ValueError(f"incorrect quadratic polynomial for output {(i,j)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes", type=int, nargs="*", metavar="N")
    for n in parser.parse_args().sizes or range(3, 9):
        gates, outputs = scheme(n)
        verify(n, gates, outputs)
        print(f"{n}x{n}: {len(gates)} distinct products; all {n*n} output polynomials agree.")


if __name__ == "__main__":
    main()
