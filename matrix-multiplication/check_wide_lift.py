"""Verify all trace coefficients of the free-origin narrow lifts at 18 and 20.

Run python3 -B -S check_wide_lift.py. The original integer proof uses
module constants in both IntegerMap and verify. Load a private instance
for each order to leave the order-16 checker and its imports unchanged.
"""
from importlib.util import module_from_spec, spec_from_file_location
from math import comb
from pathlib import Path


def verify(n):
    if n not in (18, 20):
        raise ValueError("expected order 18 or 20")
    source = Path(__file__).with_name("check_lift_identity.py")
    spec = spec_from_file_location(f"_integer_lift_{n}", source)
    proof = module_from_spec(spec)
    spec.loader.exec_module(proof)
    d = n//2
    proof.N, proof.SIZE = n, n*n
    # Triangles, both ordinary directions, boundary edges and center.
    proof.RANK = 16*comb(d+1, 3) + 12*d*(d-1) + 26*d + 10
    result = proof.verify()
    if result["rank"] != {18: 3028, 20: 3990}[n] or result["coefficients"] != n**6:
        raise ArithmeticError("unexpected rank or coefficient count")
    return dict(order=n, **result, denominator_bits=result["common"].bit_length())


if __name__ == "__main__":
    for order in (18, 20):
        print("Verified tr(ABC) and row-major test transpose", verify(order), flush=True)
