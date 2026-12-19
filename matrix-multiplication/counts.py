"""Construct scalar and bilinear product-count bounds for square complex matrices."""
import argparse
from functools import cache


# Exact base formulas. See README.md for their sources and coefficient checks.
BASE_PRODUCTS = {2: 7, 3: 23, 4: 48, 5: 93, 6: 153, 7: 249, 8: 336}
# Independent one-input products per inner index pair. The size-5
# certificate uses four elementary shears. See shared-corrections.md.
CORRECTION_RANK = {4: 46, 5: 85}


def block_bound(d, size, mixed_inputs):
    products = BASE_PRODUCTS[d]
    cost = products * upper_bound(size, mixed_inputs)[0]
    method = f"{products} block products of size {size} (base {d})"
    if mixed_inputs and size > 1 and d in CORRECTION_RANK:
        pairs = size*(size-1)//2
        shared = products * (size*size + size*pairs) + CORRECTION_RANK[d]*pairs
        if shared < cost:
            return shared, f"base {d} with shared scalar corrections at size {size}"
    return cost, method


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
    for d in BASE_PRODUCTS:
        # Only bilinear formulas are used at the outer level on matrix blocks.
        block = (n + d - 1) // d
        cost, method = block_bound(d, block, mixed_inputs)
        if cost < best[0]:
            best = cost, method

        # Alternatively recurse only on the leading d*q square. All terms
        # A_ij B_jk with at least one index outside that square are classical.
        q, remainder = divmod(n, d)
        if q and remainder:
            fringe = n**3 - (d*q)**3
            cost, method = block_bound(d, q, mixed_inputs)
            if cost + fringe < best[0]:
                best = cost + fringe, f"{method} plus {fringe} fringe products"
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
