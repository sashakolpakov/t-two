"""Recover a finite, rational atomic tensor measure from normalized ball-scan moments.

Run with Python 3 and SymPy. The synthetic acquisition integrates polynomials
over actual balls exactly. The decoder receives only those integrals.
"""
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb
import random

import sympy as sp


def ball_moments(direction, radius):
    """Moments of direction dot Y, where Y is uniform in the ambient ball."""
    dimension = len(direction)
    squared_length = sum(x*x for x in direction)
    if squared_length == 0 or radius <= 0:
        raise ValueError("Use a nonzero projection and a positive radius.")

    @cache
    def kernel(k):
        if k == 0:
            return Q(1)
        if k % 2:
            return Q(0)
        return kernel(k-2) * (k-1) * squared_length * radius**2 / (dimension+k)

    return kernel, squared_length


def scan_instrument(atoms, direction, radius):
    """Exact scalar and first-mixed polynomial integrals of the normalized field."""
    dimension = len(direction)
    kernel, squared_length = ball_moments(direction, radius)
    projected = [(weight, loc, sum(direction[j]*v for j, v in loc.items()))
                 for weight, loc in atoms]

    @cache
    def integral_power(s, k):
        return sum(comb(k, h) * s**h * kernel(k-h) for h in range(k+1))

    def scalar(k):
        return sum(w * integral_power(s, k) for w, _, s in projected)

    def mixed(k):
        # Integrate (u+Y)(s+a.Y)^k for each translated ball.
        radial = sum(w * sum(comb(k, h)*s**h*kernel(k-h+1)
                             for h in range(k+1)) for w, _, s in projected)
        values = [radial * a / squared_length for a in direction]
        for w, loc, s in projected:
            coefficient = w * integral_power(s, k)
            for j, v in loc.items():
                values[j] += coefficient * v
        assert len(values) == dimension
        return values

    return scalar, mixed


def recover(direction, radius, scalar, mixed):
    """Use positivity and unit norms to detect unresolved projection collisions."""
    kernel, squared_length = ball_moments(direction, radius)

    @cache
    def moment(k):
        return scalar(k) - sum(comb(k,h)*kernel(k-h)*moment(h) for h in range(k)
                               if (k-h) % 2 == 0)

    # Monic orthogonal polynomials. Their squared norms are the successive
    # Hankel pivots. The first zero gives the node polynomial.
    previous, polynomial, previous_norm = [], [Q(1)], Q(1)
    while True:
        square = [Q(0)] * (2*len(polynomial)-1)
        for i, a in enumerate(polynomial):
            for j, b in enumerate(polynomial):
                square[i+j] += a*b
        norm = sum(c*moment(k) for k,c in enumerate(square))
        if norm == 0:
            break
        shift = sum(c*moment(k+1) for k,c in enumerate(square))/norm
        following = [Q(0)] + polynomial
        for i, c in enumerate(polynomial):
            following[i] -= shift*c
        for i, c in enumerate(previous):
            following[i] -= norm*c/previous_norm
        previous, polynomial, previous_norm = polynomial, following, norm

    # The example uses rational projected nodes. For nonrational real nodes
    # the theorem uses isolated real roots of the very same polynomial.
    x = sp.Symbol("x")
    roots = sp.Poly.from_list(polynomial[::-1], x, domain=sp.QQ).ground_roots()
    nodes = sorted(Q(root) for root in roots)
    order = len(polynomial)-1
    if len(nodes) != order:
        raise ValueError("This rational implementation requires all projected roots rational.")

    first_mixed = []
    for k in range(order):
        radial = sum(comb(k,h)*kernel(k-h+1)*moment(h) for h in range(k+1))/squared_length
        values = [v - radial*a for v, a in zip(mixed(k), direction, strict=True)]
        for h in range(k-2, -1, -2):
            coefficient = comb(k,h)*kernel(k-h)
            for j,v in first_mixed[h].items():
                values[j] -= coefficient*v
        first_mixed.append({j:v for j,v in enumerate(values) if v})

    answer = []
    for s in nodes:
        # Synthetic division yields the Lagrange numerator P(z)/(z-s).
        descending = []
        coefficient = Q(0)
        for c in reversed(polynomial[1:]):
            coefficient = coefficient*s + c
            descending.append(coefficient)
        numerator = descending[::-1]
        denominator = sum(c*s**k for k,c in enumerate(numerator))
        mass = sum(c*moment(k) for k,c in enumerate(numerator))/denominator
        center = {}
        for k,c in enumerate(numerator):
            for j,v in first_mixed[k].items():
                center[j] = center.get(j,0) + c*v
        center = {j:v/(denominator*mass) for j,v in center.items() if v}
        answer.append((mass, center))
    separated = all(sum(v*v for v in center.values()) == 1 for _,center in answer)
    return separated, answer


def check_simple(center):
    """Extract and verify three matrix linear forms using a nonzero pivot."""
    pivot, value = next(iter(center.items()))
    i0, tail = divmod(pivot, 81)
    j0, k0 = divmod(tail, 9)
    left = [center.get((9*i+j0)*9+k0, 0) for i in range(9)]
    right = [center.get((9*i0+j)*9+k0, 0) for j in range(9)]
    test = [center.get((9*i0+j0)*9+k, 0) / value**2 for k in range(9)]
    for i, j, k in product(range(9), repeat=3):
        assert left[i]*right[j]*test[k] == center.get((9*i+j)*9+k, 0)


def multiplication_fixture():
    # Rotate the shared row index in A and C. The three row vectors of this
    # orthogonal matrix give an exact trace formula in the original basis.
    rows = ((Q(3,5), Q(4,5), 0), (Q(-4,5), Q(3,5), 0), (0, 0, 1))
    entries = range(3)
    atoms = []
    for row, h, j in product(rows, entries, entries):
        atom = {}
        for i, l in product(entries, repeat=2):
            value = row[i]*row[l]
            if value:
                index = (3*i+h)*81 + (3*h+j)*9 + (3*j+l)
                atom[index] = value
        atoms.append((Q(1), atom))
    return atoms


if __name__ == "__main__":
    atoms = multiplication_fixture()
    dimension, radius = 729, Q(1)
    # Both projections are fixed independently of the atom coordinates.
    colliding = [1]*dimension
    good, packets = recover(colliding, radius, *scan_instrument(atoms, colliding, radius))
    assert not good
    print("Collision detected from conditional barycentres on projection one:", len(packets))
    rng = random.Random(27804)
    direction = [rng.randrange(-1600,1601) for _ in range(dimension)]
    good, decoded = recover(direction, radius, *scan_instrument(atoms, direction, radius))
    assert good
    canonical = lambda terms: sorted((mass, sorted(center.items())) for mass,center in terms)
    assert canonical(decoded) == canonical(atoms)
    trace = [0]*dimension
    for mass,center in decoded:
        check_simple(center)
        for j,coefficient in center.items():
            trace[j] += mass*coefficient
    expected = {(3*i+h)*81 + (3*h+j)*9 + (3*j+i) for i,h,j in product(range(3), repeat=3)}
    assert trace == [int(j in expected) for j in range(dimension)]
    print("Recovered", len(decoded), "weighted unit atoms. All 729 trace coefficients verified.")
