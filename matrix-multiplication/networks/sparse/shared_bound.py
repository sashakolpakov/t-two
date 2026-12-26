"""Exact certificate for §20.10 and a comparison isolating shared linear maps.

Use python3 -B -S shared_bound.py, from any directory. No GPU required.
All counts include full recovery. The finite proof compares shifted prices
at both endpoints of each interval of x=(a+b+D)/T. It makes no timing claim.
"""
from fractions import Fraction as F
from pathlib import Path
import sys

import weighted_cycle as cycle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import heavy
import weighted_bound

BASE = 2048
LIMIT = F(7676, 10000)
# (t, first x, last x, R, largest input or adjusted output map charge)
CORES = ((32, 0, 1, 1517767301, 1684024327), (16, 1, 3, 31969861, 38193927))


def grid(t, side):
    """Recover slot charges using the original digit addresses and scale routes."""
    q, r, left, right, recovery = heavy.cost(t)
    u, remainder = divmod(side, q)
    assert t % 2 == 0 and u and not remainder
    assert left == right == recovery - r + q*q
    plan = heavy.circuit(t, u)
    ea, eb, ez = plan['scales_and_lost_aliases']
    maps = left + ea, right + eb, recovery + ez
    single = cycle.cost((1, 1, 1, 1), u, r, *maps)
    assert single == plan['cost_m_above_one'] == weighted_bound.weighted(t, u)[0]
    return u, r, *maps


def endpoints():
    for t, lo, hi, rank, charge in CORES:
        q = 2*t*t
        u, r, alpha, beta, gamma = grid(t, BASE)
        assert r == rank and max(alpha, beta, gamma-r+q*q) == charge
        for x in (lo, hi):
            upper = F(2*u*r + charge*x, q*q) + F(5*x, 3)
            controls = [2*BASE*F(7, 8)**j + F(5*x, 3)*F(7, 4)**j for j in range(12)]
            # Each comparison is affine in x before division by its positive control.
            assert all(upper < LIMIT * value for value in controls)
            best = min(controls)
            yield t, x, controls.index(best), upper / best


def check_graph(graph, side):
    """Independently reconstruct unshifted integer bills through each split."""
    a, b, paths, outputs = graph
    x = a+b+outputs
    assert paths > 0 and max(a, b, outputs) <= paths
    assert side >= BASE and side & (side-1) == 0
    t = 32 if x <= paths else 16
    w = cycle.cost(graph, *grid(t, BASE))
    length = BASE
    while length < side:
        w = 7*w + (5*x + 3*outputs)*length**2
        length *= 2
    direct = (2*paths*side - outputs)*side**2
    signed = [cycle.signed(graph, side, j) for j in range(side.bit_length())]
    assert direct == signed[0]
    assert w < LIMIT * min(signed)
    return w, min(signed)


def sharing(graph, side, spec):
    """Hold the circuit fixed. Pay every map once per path, then once per block."""
    a, b, paths, outputs = graph
    u, r, alpha, beta, gamma = spec
    q, rem = divmod(side, u)
    assert not rem
    independent = paths * cycle.cost((1, 1, 1, 1), *spec) + (paths-outputs)*side**2
    shared = cycle.cost(graph, *spec)
    saving = u*u*((paths-a)*alpha+(paths-b)*beta+(paths-outputs)*(gamma-r+q*q))
    assert independent - shared == saving
    return independent, shared


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    print('t  x  signed depth  shifted ratio (upper bound)')
    for t, x, depth, ratio in endpoints():
        print(t, x, depth, ratio, float(ratio))
    for graph in [(1,1,1,1), (4,4,8,4), (9,9,27,9), (16,16,64,16), (3,12,12,4),
                  (12,3,12,4), (3,4,12,12), (32,32,64,48), (1024,1024,32768,1024)]:
        for exponent in range(11, 24):
            check_graph(graph, 2**exponent)

    graph = cycle.layout(20261222)
    print('block  formula  independent  shared  arithmetic saved by sharing (%)')
    for side in cycle.SIDES:
        row = cycle.compare(graph, side)
        for j in (1, 2):
            stages = (7**j-4**j)//3
            spec = side//2**j, 7**j, 5*stages, 5*stages, 8*stages
            before, after = sharing(graph, side, spec)
            assert after == cycle.signed(graph, side, j)
            print(side, f'signed-{j}', before, after, f'{100*(before-after)/before:.5f}')
        before, after = sharing(graph, side, grid(row['t'], side))
        assert after == row['weighted_ops']
        print(side, 'weighted', before, after, f'{100*(before-after)/before:.5f}')
        if side == BASE:
            assert check_graph(graph, BASE) == (after, row['best_signed_ops'])


if __name__ == "__main__":
    main()
