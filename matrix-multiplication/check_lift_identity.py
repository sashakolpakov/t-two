"""Prove the order-16 free-origin narrow lift on every trace coefficient.

Run python3 -B -S check_lift_identity.py. Only the three emitted signed
circuits are used. Clear denominators gate by gate and encode all 256 B
matrix units as separate digits of one integer. For each A matrix unit,
an integer transpose evaluates the coefficients of all C matrix units.
This avoids building a 256 x 256 x 256 tensor.
"""
from math import lcm

from shear_potential import axis

N = 16
SIZE = N*N
RANK = 2234


class IntegerMap:
    """At wire i store den[i] times the exact value of that wire."""

    def __init__(self, tape):
        if tape.n != SIZE or len(tape.outputs) != RANK:
            raise ValueError("unexpected lift dimensions")
        self.gates = []
        den = [1]*(SIZE+1)
        bound = [0]+[1]*SIZE
        for x, y, scale in tape.gates:
            i, j = abs(x), abs(y or 0)
            if not i or (y is None) != (scale is not None):
                raise ValueError("invalid signed gate")
            if y is None:
                d = den[i]*scale.denominator
                a, b = scale.numerator, 0
            else:
                d = lcm(den[i], den[j])
                a, b = d//den[i], d//den[j]
            self.gates.append((i, a if x > 0 else -a, j, -b if (y or 0) < 0 else b))
            den.append(d)
            # Triangle inequality for the l1 norm of the scaled row.
            bound.append(abs(a)*bound[i] + abs(b)*bound[j])
        self.outputs = list(tape.outputs)
        if not all(self.outputs):
            raise ValueError("invalid output wire")
        self.den = [den[abs(i)] for i in self.outputs]
        self.bound = [bound[abs(i)] for i in self.outputs]

    def forward(self, data):
        wires = [0, *data]
        for i, a, j, b in self.gates:
            wires.append(a*wires[i]+b*wires[j])
        return [wires[i] if i > 0 else -wires[-i] for i in self.outputs]

    def transpose(self, data):
        wires = [0]*(SIZE+1+len(self.gates))
        for i, v in zip(self.outputs, data, strict=True):
            wires[abs(i)] += v if i > 0 else -v
        for i, a, j, b in reversed(self.gates):
            v = wires.pop()
            if v:
                wires[i] += a*v
                if b:
                    wires[j] += b*v
        return wires[1:]


def verify():
    tapes = [axis(N, slot, pin=False, narrow=True) for slot in range(3)]
    a, b, c = map(IntegerMap, tapes)
    divisors = [x*y*z for x, y, z in zip(a.den, b.den, c.den, strict=True)]
    common = lcm(*divisors)
    factors = [common//d for d in divisors]
    bound = sum(w*x*y*z for w, x, y, z in
                zip(factors, a.bound, b.bound, c.bound, strict=True))
    # Each coefficient of common*(lift - trace) is at most bound+common
    # in absolute value. With radix strictly greater than this, a zero
    # evaluation forces every coefficient to vanish: reduce modulo the
    # radix, remove the constant term, divide and repeat.
    bits = (bound+common).bit_length()
    digits = [1 << (bits*j) for j in range(SIZE)]
    right = [x*w for x, w in zip(b.forward(digits), factors, strict=True)]
    target = [common*x for x in digits]
    for pos in range(SIZE):
        i, h = divmod(pos, N)
        unit = [0]*SIZE
        unit[pos] = 1
        got = c.transpose(x*y for x, y in zip(a.forward(unit), right, strict=True))
        # tr(E_ih B C) = sum_j B_hj C_ji. The gradient in row-major C
        # coordinates is (AB)^T, so place row h of B down column i.
        expected = [0]*SIZE
        expected[i::N] = target[h*N:(h+1)*N]
        if got != expected:
            q = next(k for k in range(SIZE) if got[k] != expected[k])
            raise ArithmeticError(("trace mismatch", (i, h), divmod(q, N)))

    # Separately exercise the generator's own transpose on a nonsymmetric
    # product. The exhaustive proof above does not rely on its evaluator.
    left = [(7*i+3*j)%11-5 for i in range(N) for j in range(N)]
    right = [(2*i-5*j)%13-6 for i in range(N) for j in range(N)]
    u, v = tapes[0].apply(left), tapes[1].apply(right)
    got = tapes[2].transpose([x*y for x, y in zip(u, v, strict=True)])
    expected = [sum(left[i*N+h]*right[h*N+j] for h in range(N))
                for j in range(N) for i in range(N)]
    if got != expected:
        raise ArithmeticError("test-slot transpose mismatch")
    return dict(rank=RANK, coefficients=SIZE**3, common=common, radix_bits=bits)


if __name__ == "__main__":
    print("Verified tr(ABC) and row-major test transpose", verify())
