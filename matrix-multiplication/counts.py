"""Construct scalar and bilinear product-count bounds for square complex matrices."""
import argparse
from functools import cache


# Exact base formulas. See README.md for their sources and coefficient checks.
BASE_PRODUCTS = {2: 7, 3: 23, 4: 48, 5: 93, 6: 153, 7: 249, 8: 336}


@cache
def upper_bound(n, mixed_inputs=False):
    if n < 1:
        raise ValueError("matrix size must be positive")
    best = n**3, "classical"
    if n == 1:
        return best
    if mixed_inputs:
        # For square matrices Rosowski's odd and even constructions have the
        # same count. They can be used wherever the entries are complex scalars.
        count = n * (n*n + 2*n - 1) // 2
        if count < best[0]:
            best = count, "Rosowski scalar formula"
    for d, products in BASE_PRODUCTS.items():
        # Only bilinear formulas are used at the outer level on matrix blocks.
        block = (n + d - 1) // d
        cost = products * upper_bound(block, mixed_inputs)[0]
        if cost < best[0]:
            best = cost, f"{products} block products of size {block} (base {d})"

        # Alternatively recurse only on the leading d*q square. All terms
        # A_ij B_jk with at least one index outside that square are classical.
        q, remainder = divmod(n, d)
        if q and remainder:
            fringe = n**3 - (d*q)**3
            cost = products * upper_bound(q, mixed_inputs)[0] + fringe
            if cost < best[0]:
                best = cost, f"{products} block products of size {q} plus {fringe} fringe products"
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes", type=int, nargs="+")
    sizes = parser.parse_args().sizes
    if min(sizes) < 1:
        parser.error("sizes must be positive")
    for n in sizes:
        upper, construction = upper_bound(n)
        scalar, scalar_construction = upper_bound(n, mixed_inputs=True)
        print(f"n={n}: scalar products <= {scalar} via {scalar_construction}")
        print(f"  Bilinear: {2*n*n - 1} <= R_C(n) <= {upper} via {construction}")
