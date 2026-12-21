"""Exact product perturbation moments of the free-origin order-16 lift.

Run python3 -B -S lift_moments.py. This uses the rational linear tapes
only. No GPU, generated tables or external packages are required.

In each trace slot let M represent the linear form tr(M^T X). Changing
all three M to P^{-1} M P amounts to applying P^{-T} X P^T in every
slot. The product of the three transformed arguments has the original
trace by cancellation. For an ordinary matrix product transform the two
inputs this way and recover C = P^T C' P^{-T}.

J is the sum over products of the three squared Frobenius norms multiplied
together. With independent isotropic inputs, exact maps and independent
centered relative product errors of variance sigma^2, the ratio of RMS
error to RMS output is sigma sqrt(J/16^3). Actual FP32 evaluation also
rounds the maps and reductions. This calculation gives no device bound.
"""
from fractions import Fraction as Q
from math import comb, lcm, prod, sqrt

from shear_potential import axis


D = 8
N = 2*D
# The output tape lists triangles, both directions of every ordinary
# edge with the full paths, then the boundary edges and the center.
STAGES = (("triangles", 16*comb(D+1, 3)), ("ordinary", 12*D*(D-1)),
          ("boundary", 26*D), ("center", 10))


def frame(x, inverse=False, transpose=False):
    """Apply P or one of its inverse and transpose variants to a column.

    On mean-zero halves P acts by [[1/2,0],[-1/4,1]]. On their means it
    acts by [[1,0],[1/4,1/2]]. All four variants have the same cost.
    The two totals take 14 additions. The shared corrections take one
    addition or subtraction and two scales. Each of eight pairs takes
    three additions and two scales, giving 39 + 18 = 57 gates.
    """
    u, v = x[:D], x[D:]
    U, V = sum(u[1:], u[0]), sum(v[1:], v[0])
    a, b, c = (2, Q(1, 2), Q(-1, 8)) if inverse else (Q(1, 2), Q(-1, 4), Q(1, 16))
    if transpose:
        h, k = c*(U+V), -c*V
        return [a*s+b*t+h for s, t in zip(u, v, strict=True)] + [t+k for t in v]
    h, k = c*U, c*(U-V)
    return [a*s+h for s in u] + [b*s+t+k for s, t in zip(u, v, strict=True)]


def frame_tables():
    """Check inverse and adjoint on every unit vector and clear denominators."""
    units = [[int(i == j) for i in range(N)] for j in range(N)]
    for inverse in (False, True):
        for transpose in (False, True):
            cols = [frame(e, inverse, transpose) for e in units]
            for i, x in enumerate(cols):
                assert frame(x, not inverse, transpose) == units[i]
                assert frame(units[i], inverse, not transpose) == [v[i] for v in cols]

    def columns(inverse, transpose, scale):
        for e in units:
            values = [scale*q for q in frame(e, inverse, transpose)]
            assert all(int(x) == x for x in values)
            yield tuple((i, int(x)) for i, x in enumerate(values) if x)

    # The columns of M transform by P^{-1}, the rows by P^T when
    # represented as column vectors. Integer tables use scales 8 and 16.
    return tuple(columns(True, False, 8)), tuple(columns(False, True, 16))


def sparse_rows(slot):
    """Expand one signed tape into exact row-major coefficient forms."""
    tape = axis(N, slot, False, narrow=True)
    assert tape.n == N*N and len(tape.outputs) == sum(r for _, r in STAGES)
    wires = [{}] + [{i: Q(1)} for i in range(tape.n)]

    def read(i):
        row = wires[abs(i)]
        return row if i > 0 else {j: -x for j, x in row.items()}

    for a, b, c in tape.gates:
        if b is None:
            assert isinstance(c, (int, Q))
            row = {j: c*x for j, x in read(a).items()}
        else:
            assert c is None
            row = read(a).copy()
            for j, x in read(b).items():
                y = row.get(j, 0) + x
                if y:
                    row[j] = y
                else:
                    row.pop(j)
        wires.append(row)
    for wire in tape.outputs:
        yield read(wire)


def moments(row, left, right):
    """Squared norms of M and P^{-1} M P with integer intermediate sums."""
    den = lcm(*(x.denominator for x in row.values()))
    base = 0
    partial = {}
    for pos, x in row.items():
        v = x.numerator*(den//x.denominator)
        base += v*v
        i, j = divmod(pos, N)
        for r, w in left[i]:
            key = r*N+j
            partial[key] = partial.get(key, 0) + v*w
    result = {}
    for pos, v in partial.items():
        if v:
            i, j = divmod(pos, N)
            for col, w in right[j]:
                key = i*N+col
                result[key] = result.get(key, 0) + v*w
    return Q(base, den**2), Q(sum(x*x for x in result.values()), (8*16*den)**2)


def verify():
    tables = frame_tables()
    # Keep only two rational numbers per term between slots.
    slots = [[moments(row, *tables) for row in sparse_rows(s)] for s in range(3)]
    totals = {}
    start = 0
    for name, count in STAGES:
        terms = range(start, start+count)
        totals[name] = tuple(sum(prod(slot[i][j] for slot in slots) for i in terms)
                             for j in (0, 1))
        start += count
    assert start == 2234
    totals["all"] = tuple(map(sum, zip(*totals.values(), strict=True)))
    assert totals["all"] == (Q(73686295000094217965, 8003008282752),
                             Q(103109725951579018116845, 32780321926152192))
    return totals


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    checked = verify()
    print("stage,baseline_J,frame_J")
    for stage, (base, changed) in checked.items():
        print(stage, base, changed, sep=",")
    print("RMS factors", *(sqrt(j/N**3) for j in checked["all"]))
    print("Additional gates per leaf position", 6*N*57)
