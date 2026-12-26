"""Reproduce policy.csv and verify the comparisons in README.md.

Run python3 -B -S check.py to check or add --write to regenerate the table.
Only Python's standard library and the local arithmetic checkers are used.
"""
import argparse
import csv
from dataclasses import dataclass
from fractions import Fraction as F
from io import StringIO
from math import isqrt
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
NET = HERE.parents[1]
sys.path[:0] = [str(NET), str(NET.parent)]
import heavy
from cycle_weights import cost as unscaled
from sparse import weighted_cycle
from weighted_bound import weighted

DENSE = (1, 1, 1, 1)
CYCLE = (32, 32, 64, 48)
FLOORS = (1, 64, 128, 256)
CAP = 48 * 2**30
CASES = (("dense", DENSE, (5120, 10240, 20480)),
         ("cycle16", CYCLE, (512, 1024, 2048, 2560, 4096)))
D2 = (20, 3990, 11309, 10856, 11946)


@dataclass(frozen=True)
class Plan:
    label: str
    leaf: int
    ops: int
    extra: int


def binary(j):
    stages = sum(7**i * 4**(j-i-1) for i in range(j))
    return 2**j, 7**j, 5*stages, 5*stages, 8*stages


def grid(t, u):
    """Even-t maps from the routed address counts, checked against §16.1."""
    assert t % 2 == 0 and t >= 4
    side, rank, *base = unscaled(t)
    bill = heavy.circuit(t, u)
    charges = tuple(x+y for x,y in zip(base, bill["scales_and_lost_aliases"], strict=True))
    dense = (rank*(2*u-1)+sum(charges))*u*u
    assert side == 2*t*t
    assert dense == bill["cost_m_above_one"]
    assert (dense, rank*u**3) == weighted(t,u)
    return side, rank, *charges


def coefficients(spec):
    """Coefficients of (T*L, a, b, D) in the unpeeled bill divided by L²."""
    s, r, left, right, out = spec
    return F(2*r,s**3), F(left,s*s), F(right,s*s), F(out-r,s*s)


def difference(left, right):
    return tuple(a-b for a,b in zip(coefficients(left), coefficients(right), strict=True))


def verify_thresholds():
    # Check the constants of the support-uniform comparisons, exactly.
    p, a, b, d = difference(binary(5), D2)
    assert (p,a,b,d) == (F(11599,409600),-F(66151,25600),-F(37159,25600),F(122841,25600))
    assert max(n % 20 for n in range(0,160,32)) == 16
    penalty = 3*(2-coefficients(D2)[0])*16
    assert p*1856+a+b-penalty == F(5151,12800)
    p, a, b, d = difference(binary(6), D2)
    assert (p,a,b,d) == (-F(327383,3276800),F(1836271,102400),F(1952239,102400),F(2592239,102400))
    assert p*640+a+b+d == -F(166911,102400)
    # Signed minus weighted at an identical square leaf side.
    for j, t, expected in ((5,4,(-19644,-10090,-12278,-11938)),
                           (7,8,(6436,292422,265258,268398))):
        s, w = binary(j), grid(t,1)
        assert s[0] == w[0]
        assert (2*(s[1]-w[1]),s[2]-w[2],s[3]-w[3],s[4]-s[1]-w[4]+w[1]) == expected


def offers(graph, side):
    a, b, t, d = graph
    x = a+b+d
    direct = (2*t*side-d)*side**2

    def candidate(name, spec):
        s, r, left, right, out = spec
        u, rem = divmod(side,s)
        assert u and (not rem or name == "D2")
        core = s*u
        maps = (left*a+right*b+out*d)*u*u
        dots = t*r*(2*u-1)*u*u
        merges = (t-d)*r*u*u
        strips = 2*t*rem*core**2 + (2*t*side-d)*(side**2-core**2)
        ops = dots+merges+maps+strips
        # Independent algebraic check, including the output charge on the fringe.
        bill = sum(k*v for k,v in zip(coefficients(spec),(t*core,a,b,d),strict=True))
        assert ops == core**2*bill + direct - (2*t*core-d)*core**2
        return Plan(name, u, ops, 4*x*r*u*u if s > 1 else 0)

    signed = [candidate(f"S{j}",binary(j)) for j in range(side.bit_length())
              if side % 2**j == 0]
    assert signed[0].ops == direct
    for j, opt in enumerate(signed):
        assert opt.ops == weighted_cycle.signed(graph,side,j)
        if j:
            assert signed[j-1].ops-opt.ops == 7**(j-1)*opt.leaf**2*(2*t*opt.leaf-5*x)
    d2 = candidate("D2",D2)
    f = 20*d2.leaf
    assert direct-d2.ops == d2.leaf**2 * (401*t*f-11309*a-10856*b-8356*d)
    grids = []
    for digit in range(3,isqrt(side//2)+1):
        u, rem = divmod(side,2*digit**2)
        if rem:
            continue
        # None of these sides has an odd square divisor > 1.
        assert digit % 2 == 0
        option = candidate(f"W{digit}",grid(digit,u))
        if graph == CYCLE:
            ref = weighted_cycle.weighted(graph,side,digit)
            assert (option.ops,option.extra) == (ref["weighted_ops"],ref["weighted_leaf_bytes"])
        grids.append(option)
    return signed, d2, grids


def cheapest(options):
    return min(options, key=lambda v:(v.ops,v.extra,v.label), default=None)


def saving(baseline, option):
    if option is None:
        return ""
    return f"{100*(baseline.ops-option.ops)/baseline.ops:.4f}"


def rows():
    for kind, graph, sides in CASES:
        a, b, _, d = graph
        for side in sides:
            arrays = 4*(a+b+d)*side**2
            signed, d2, grids = offers(graph,side)
            direct = signed[0]
            for floor in FLOORS:
                allowed = [v for v in signed+[d2]+grids if v.leaf >= floor]
                control = cheapest(v for v in signed if v.leaf >= floor)
                challenger = d2 if d2.leaf >= floor else None
                grid_plan = cheapest(v for v in grids if v.leaf >= floor)
                best = cheapest(allowed)
                # Reselect from *all* candidates after imposing the array cap.
                limited = cheapest(v for v in allowed if arrays+v.extra <= CAP)
                assert limited is not None and limited.ops >= best.ops
                if side >= 1856 and challenger:
                    assert side%64 == 0
                    assert (challenger.ops < control.ops) == (side//64 < floor)
                yield dict(case=kind, order=side if graph == DENSE else 16*side,
                           block=side, min_leaf=floor, base_bytes=arrays,
                           direct_ops=direct.ops, signed=control.label,
                           signed_leaf=control.leaf, signed_ops=control.ops,
                           signed_extra_bytes=control.extra,
                           signed_vs_direct_pct=saving(direct,control),
                           d2_leaf=d2.leaf, d2_strip=side%20,
                           d2_ops=d2.ops if challenger else "",
                           d2_extra_bytes=d2.extra if challenger else "",
                           d2_vs_signed_pct=saving(control,challenger),
                           weighted=grid_plan.label if grid_plan else "",
                           weighted_leaf=grid_plan.leaf if grid_plan else "",
                           weighted_ops=grid_plan.ops if grid_plan else "",
                           weighted_extra_bytes=grid_plan.extra if grid_plan else "",
                           weighted_vs_signed_pct=saving(control,grid_plan),
                           least_ops_method=best.label, cap48_method=limited.label,
                           cap48_ops=limited.ops, cap48_total_bytes=arrays+limited.extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate policy.csv")
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    verify_thresholds()
    for seed in (20261222,20261223):
        assert weighted_cycle.layout(seed) == CYCLE
    result = list(rows())
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=result[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
    target = HERE/"policy.csv"
    data = stream.getvalue().encode()
    if args.write:
        target.write_bytes(data)
    if data != target.read_bytes():
        raise SystemExit("policy.csv differs from the reconstructed table")
    print(f"Verified {len(result)} rows, the depth-five and depth-six thresholds, and the order-32 and order-128 grids.")


if __name__ == "__main__":
    main()
