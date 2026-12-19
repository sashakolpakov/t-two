"""Construct scalar and bilinear product-count bounds for square complex matrices."""
import argparse
from functools import cache


# Exact base formulas. See README.md for their sources and coefficient checks.
BASE_PRODUCTS = {2: 7, 3: 23, 4: 48, 5: 93, 6: 153, 7: 249, 8: 336, 32: 14180}
# Sufficient one-input products per inner index pair. Size 5 uses four
# elementary shears. Size 32 uses repeated right factors of the LITA formula.
CORRECTION_COUNT = {3: 20, 4: 46, 5: 85, 6: 144, 7: 235, 8: 322, 32: 13463}


def shared_cost(products, dimension, k):
    pairs = k*(k-1)//2
    return products * (k*k + k*pairs) + dimension*pairs


def block_bound(d, size, mixed_inputs):
    products = BASE_PRODUCTS[d]
    cost = products * upper_bound(size, mixed_inputs)[0]
    method = f"{products} block products of size {size} (base {d})"
    if mixed_inputs and size > 1 and d in CORRECTION_COUNT:
        shared = shared_cost(products, CORRECTION_COUNT[d], size)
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
    if mixed_inputs:
        # On product curves the ranks of the full lists of sampled squares
        # multiply. Reconstruct the corrections globally across block levels.
        d, terms, dimension = 16, 48**2, 46**2
        while d <= n:
            q = n // d
            for k, fringe in (((n+d-1)//d, 0), (q, n**3 - (q*d)**3)):
                cost = shared_cost(terms, dimension, k) + fringe
                if cost < best[0]:
                    best = (cost, f"size-{d} outer tensor power, {dimension} shared "
                                  f"corrections per inner pair, {fringe} fringe products")
            d, terms, dimension = 4*d, 48*terms, 46*dimension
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
