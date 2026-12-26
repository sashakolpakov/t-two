"""Exact arithmetic and materialized array sizes on a shared block-sparse graph.

Print CSV for the q-cycle or specify --support A B T D (counts, not matrices).
Use Python 3.10+ with no dependencies. See depths.md for conventions and proof.
"""
import argparse
import csv
from fractions import Fraction
import sys

# Identity coordinates, raw.energy in ../mean-search.json.
D2_PHI = Fraction(100713697684236460529, 3439853568000)


def rows(side, support):
    a, b, t, d = support
    x = a + b + d
    direct = (2*t*side - d)*side**2
    previous = direct
    for level in (0, 1, 2, 3, None):
        if level is None:
            if side % 20:
                continue
            method = "D2"
            s, rank, left, right, out = 20, 3990, 11309, 10856, 11946
            phi = D2_PHI
        else:
            s = 2**level
            if side % s:
                continue
            method = "direct" if not level else f"signed{level}"
            rank = 7**level
            stages = sum(7**i * 4**(level-i-1) for i in range(level))
            left = right = 5*stages
            out = 8*stages
            phi = Fraction(32**level)

        u = side//s
        products = rank*t*u**3
        sums = rank*u*u*(t*(u-1) + t-d)
        maps = (left*a + right*b + out*d)*u*u
        total = products + sums + maps
        vs_hs2 = ""
        if level is None:
            expected = (401*t*side - 11309*a - 10856*b - 8356*d)*(side//20)**2
            if direct-total != expected:
                raise ArithmeticError("D2 versus direct")
            if side % 80 == 0:
                gap = (2191*t*side - 134444*a - 127196*b - 87196*d)*(side//80)**2
                if previous-total != gap:
                    raise ArithmeticError("D2 versus HS2")
                vs_hs2 = f"{100*gap/previous:.6f}"
        else:
            if level and previous-total != 7**(level-1)*u*u*(2*t*u - 5*x):
                raise ArithmeticError("signed recursion")
            previous = total

        leaf = 4*x*rank*u*u if level != 0 else 0
        boundary = leaf + 4*x*side**2 if level != 0 else 0
        yield dict(a=a, b=b, T=t, D=d, side=side, method=method, leaf_side=u,
                   products=products, sums=sums, maps=maps, total=total,
                   saved_ops=direct-total, saved_pct=f"{100*(direct-total)/direct:.6f}",
                   saved_vs_hs2_pct=vs_hs2, phi_ratio=f"{float(phi/s**3):.6f}",
                   leaf_array_bytes=leaf, map_boundary_bytes=boundary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    graph = parser.add_mutually_exclusive_group()
    graph.add_argument("--q", type=int, default=16, help="cycle size (default 16)")
    graph.add_argument("--support", nargs=4, type=int, metavar=("A","B","T","D"))
    parser.add_argument("--sides", nargs="+", type=int, default=[2048, 4096, 2560])
    args = parser.parse_args()
    if args.q < 3 or min(args.sides) <= 0:
        parser.error("the cycle requires q >= 3 and all sides must be positive")
    q = args.q
    support = args.support or (2*q, 2*q, 4*q, 3*q)
    a, b, t, d = support
    if min(support) <= 0 or not max(a,b,d) <= t <= min(a*b,a*d,b*d):
        parser.error("inconsistent counts for a nonempty graph")
    records = [row for side in args.sides for row in rows(side, support)]
    writer = csv.DictWriter(sys.stdout, fieldnames=records[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)


if __name__ == "__main__":
    main()
