"""Check the BILR cyclic tensor and its residual ranks using exact arithmetic."""
from collections import Counter
from fractions import Fraction
from itertools import combinations, product

# BILR, Appendix A.3. Signed ij represents X -> +/-X_ij.
CUBES = ("22 33", "11")
ORBITS = {
    62: ("33", "-22 32", "22 23"),
    63: ("21 22", "-11 -13", "-12"),
    64: ("-31", "12", "-22 -23"),
    65: ("-13", "12 -31 -32", "21 -31"),
    66: ("12 13 -32 -33", "31", "11 -21 31"),
    67: ("32 33", "22", "-11 -13 21 23 -31 -33"),
    68: ("-22 -31", "11 13 -21 31", "12 -32 -33"),
}


def coordinate_form(terms):
    entries = {}
    for term in terms.split():
        i, j = map(int, term.lstrip("-"))
        entries[3 * (i - 1) + j - 1] = -1 if term.startswith("-") else 1
    return entries


def add_product(tensor, factors):
    for (i, a), (j, b), (k, c) in product(*(f.items() for f in factors)):
        tensor[i, j, k] += a * b * c


def trace_tensor(n):
    """tr(ABC) = sum_{ijk} A_ij B_jk C_ki."""
    return Counter({(n*i+j, n*j+k, n*k+i): 1 for i, j, k in product(range(n), repeat=3)})


def cyclic_orbit(terms):
    a, b, c = map(coordinate_form, terms)
    tensor = Counter()
    for factors in ((a, b, c), (b, c, a), (c, a, b)):
        add_product(tensor, factors)
    return tensor


def flattening(tensor, dimension):
    return [[tensor[i, j, k] for j, k in product(range(dimension), repeat=2)]
            for i in range(dimension)]


def rational_rank(rows):
    """Exact elimination on a rectangular matrix."""
    pivots = {}
    for row in rows:
        v = list(map(Fraction, row))
        for j in sorted(pivots):
            if v[j]:
                factor = v[j]
                v = [x - factor * y for x, y in zip(v, pivots[j])]
        j = next((i for i, value in enumerate(v) if value), None)
        if j is not None:
            pivots[j] = [value / v[j] for value in v]
    return len(pivots)


def main():
    pieces = {label: cyclic_orbit(terms) for label, terms in ORBITS.items()}
    target = trace_tensor(3)
    reconstructed = Counter()
    for text in CUBES:
        f = coordinate_form(text)
        add_product(reconstructed, (f, f, f))
    for piece in pieces.values():
        reconstructed.update(piece)
    for key in product(range(9), repeat=3):
        if reconstructed[key] != target[key]:
            raise ValueError(f"coefficient {key}: got {reconstructed[key]}, expected {target[key]}")
    print("Published 23-term tensor: all 729 coefficients agree.")
    for k in range(3):
        limit = 1 + 3*k
        histogram = Counter()
        survivors = []
        for moving in combinations(pieces, k):
            residual = target.copy()
            for label, piece in pieces.items():
                if label not in moving:
                    residual.subtract(piece)
            rank = rational_rank(flattening(residual, 9))
            histogram[rank] += 1
            if rank <= limit:
                survivors.append(moving)
        print(f"{k} free orbit(s), limit {limit}: rank counts {dict(sorted(histogram.items()))}")
        print(f"  Passing this necessary test: {survivors}")


if __name__ == "__main__":
    main()
