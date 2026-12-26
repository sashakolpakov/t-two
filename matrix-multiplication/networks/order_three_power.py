"""Exact power comparisons and examples for the sixth-power concentration identity."""
from collections import Counter
from fractions import Fraction
from itertools import product
from math import prod
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check import CUBES, ORBITS, coordinate_form


def root_bounds(value, order, denominator=100000):
    """Bracket a nonnegative rational root on a rational grid."""
    bounds_numerator = value.numerator * denominator**order
    scale = value.denominator
    low, high = 0, denominator
    while high**order * scale < bounds_numerator:
        high *= 2
    while high - low > 1:
        mid = (low + high) // 2
        if mid**order * scale < bounds_numerator:
            low = mid
        else:
            high = mid
    return Fraction(low, denominator), Fraction(high, denominator)


def power_interval(squared_norms, reciprocal_power):
    low = high = 0
    for square, count in squared_norms.items():
        lo, hi = root_bounds(Fraction(square), 2 * reciprocal_power)
        low += count * lo
        high += count * hi
    return low, high


def compare_powers():
    weights = Counter(len(coordinate_form(cube))**3 for cube in CUBES)
    for orbit in ORBITS.values():
        weights[prod(len(coordinate_form(form)) for form in orbit)] += 3
    assert weights == {1: 1, 2: 3, 4: 6, 6: 3, 8: 1, 12: 6, 24: 3}
    simplex = {27: 1, Fraction(27, 8): 24}
    assert power_interval(weights, 16)[1] < Fraction('24.370')
    assert power_interval(weights, 8)[1] < Fraction('25.839')
    assert power_interval(simplex, 16)[0] > Fraction('26.037')
    assert power_interval(simplex, 8)[0] > Fraction('27.123')
    upper = power_interval(weights, 100)[1] + power_interval(weights, 1)[1] / 10
    assert upper < Fraction('29.504')
    print('Certified multiscale upper bound at p = 1/100:', upper)


def sixth_power_excess(law):
    dim = len(law[0][0])
    assert sum(prob for _, prob in law) == 1
    assert all(sum(prob*x[i] for x, prob in law) == 0 for i in range(dim))
    for i, j in product(range(dim), repeat=2):
        assert sum(prob*x[i]*x[j] for x, prob in law) == int(i == j)
    a = 2 * (dim + 1)
    radial_variance = sum(prob*(sum(v*v for v in x) - dim)**2 for x, prob in law)
    sixth = pair_excess = 0
    for (x, px), (y, py) in product(law, repeat=2):
        distance_sq = sum((u-v)**2 for u, v in zip(x, y, strict=True))
        sixth += px*py*distance_sq**3
        pair_excess += px*py*distance_sq*(distance_sq-a)**2
    excess = sixth - 2*dim*a*a
    assert excess == pair_excess + 4*a*radial_variance
    return excess


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks require assertions')
    compare_powers()
    cube = list(product((-1, 1), repeat=3))
    tetra = [(x, Fraction(1, 4)) for x in cube if prod(x) == 1]
    assert sixth_power_excess(tetra) == 0
    assert sixth_power_excess([(x, Fraction(1, 8)) for x in cube]) > 0
    varying_radii = [((0, 0, 0), Fraction(1, 4))]
    for i, sign in product(range(3), (-1, 1)):
        varying_radii.append((tuple(2*sign*int(i == j) for j in range(3)), Fraction(1, 8)))
    assert sixth_power_excess(varying_radii) > 0
    print('Verified sixth-power excess on three centered isotropic laws.')
