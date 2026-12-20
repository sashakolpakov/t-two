"""Verify published square matrix multiplication schemes from the Lille catalogue.

Run `python3 catalogue.py` for all five sizes, or supply sizes as arguments.
By default load_scheme fetches the pinned Maple data from fmm.univ-lille.fr.
The Maple tensor file stores its third factor transposed relative to the
output of A.B, so all three factors already pair entrywise with A, B, C in
the trilinear form tr(ABC).
"""
import argparse
import bz2
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import lcm
from pathlib import Path
import re
from urllib.request import urlopen


# Number of summands and SHA-256 of the original compressed download.
CATALOGUE = {
    4: (48, "5e6c6488e9982961d8d476dcc09972ce7de7a74a1deb0c913fbd309679ba2c49"),
    5: (93, "087fcb6c29dbfc3d376536e0a86a316b6f710c7e83ac988db264267a74ca328e"),
    6: (153, "ec071e2a877cd87a510a1be2537442fd15b4c7d8852ffe4b7d6b6f532e376860"),
    7: (249, "57ca4ba0d8bdc291031e0faad95a06111e166e268d9cf06620b4ba7170f7a77c"),
    8: (336, "7c4a192f72575f3264565ddba650c6ad71151b1b9bf1bf0f39c62e088fbf7a59"),
}


def load_scheme(n, source=None):
    """Return triples of row-major coefficient tuples for the pinned n×n scheme."""
    count, digest = CATALOGUE[n]
    url = f"https://fmm.univ-lille.fr/{n}x{n}x{n}_tensor.mpl.bz2"
    if source is None:
        with urlopen(url, timeout=30) as response:
            data = response.read()
    else:
        data = Path(source).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Lille archive hash mismatch for {url}")

    source = bz2.decompress(data).decode("ascii")
    line = next(line for line in source.splitlines() if line.startswith("Tensor:="))
    # These five pinned files contain literal matrices with no free parameters.
    triads = line.split("Triad([")[1:]
    matrix_pattern = rf"Matrix\({n}, {n}, \[\[(.*?)\]\]\)"
    scheme = []
    for triad in triads:
        factors = []
        for entries in re.findall(matrix_pattern, triad):
            rows = [row.split(",") for row in entries.split("],[")]
            if len(rows) != n or any(len(row) != n for row in rows):
                raise ValueError("unexpected matrix shape in Lille tensor")
            factors.append(tuple(Fraction(x) if "/" in x else int(x)
                                 for row in rows for x in row))
        if len(factors) != 3:
            raise ValueError("expected three matrices in a Lille triad")
        scheme.append(tuple(factors))
    if len(scheme) != count:
        raise ValueError(f"expected {count} summands, found {len(scheme)}")
    return scheme


def verify(n, scheme):
    """Compare every entry of the reconstructed tensor with tr(ABC)."""
    dim = n * n
    # Clear denominators once to keep every multiply-add in integer arithmetic.
    scale = lcm(*(x.denominator for term in scheme for factor in term for x in factor))
    tensor = [0] * (dim ** 3)
    for term in scheme:
        left, middle, right = [
            [(i, int(scale * x)) for i, x in enumerate(factor) if x]
            for factor in term
        ]
        for i, a in left:
            for j, b in middle:
                offset = (i * dim + j) * dim
                ab = a * b
                for k, c in right:
                    tensor[offset + k] += ab * c
    unit = scale ** 3
    for i, j, k in product(range(dim), repeat=3):
        # Coefficient of A_pq B_rs C_tu is δ_qr δ_st δ_up.
        target = unit if i % n == j // n and j % n == k // n and k % n == i // n else 0
        value = tensor[(i * dim + j) * dim + k]
        if value != target:
            raise ValueError(f"{n}x{n} coefficient {(i, j, k)}: "
                             f"got {Fraction(value, unit)}, expected {Fraction(target, unit)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes", nargs="*", type=int, metavar="N", help="4, 5, 6, 7 or 8")
    args = parser.parse_args()
    for n in args.sizes or sorted(CATALOGUE):
        if n not in CATALOGUE:
            parser.error(f"unsupported size {n}")
        scheme = load_scheme(n)
        verify(n, scheme)
        print(f"{n}x{n}: {len(scheme)} terms; all {n**6:,} coefficients agree.")


if __name__ == "__main__":
    main()
