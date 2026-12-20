"""Evaluate the ten LITA center terms using existing boundary wires.

Run with --source PATH to the pinned local generator. The saving is
relative to the boundary_origin and path_shear maps at the same rank.
"""
from fractions import Fraction

import boundary_origin
import weighted_lita as base


def saving(n):
    """Real operations saved per scalar position of a base of side n."""
    old = sum(boundary_origin.stages(n)["center"])
    if old != 174:
        raise ArithmeticError("old center charge changed")
    return old - (3*29 + 10)


def center(d, slot, tape, g, y, rows, cols, start):
    """Append only center gates. start is the first boundary gate index."""
    add, scale, total = tape.add, tape.scale, tape.total
    t = d-2
    h = Fraction(t+1, t+2)
    a = Fraction(t*t*(8*t*t+10*t+1), 3*(t+1)**2)
    half_b = Fraction(t*t, t+1)

    def existing(gate):
        return tape.n+1+tape.gates.index(gate, start)

    # Boundary alpha, beta, the input to line, and the scale in bias.
    x = -existing((g, -y[0, d, d], None))
    v = -existing((g, -y[3, d, d], None))
    z = existing((y[2, d, d], g, None))
    three_g = -existing((g, None, -3))
    hz = scale(z, h)
    X, V = add(x, hz), add(v, hz)
    mid = add(three_g, scale(z, Fraction(2*t*t+t+1, 3*(t+2))))
    u = add(scale(g, Fraction(-4*t*t, t+1)),
            scale(z, Fraction(-t*t*(4*t*t+5*t+2), 3*(t+1))))

    def first(b, value):
        return total((u, scale(value, a), scale(add(rows[b, d], cols[b, d]), half_b)))

    for triple in ((first(0, x), x, X), (-first(3, v), V, v)):
        for k in range(3):
            wire = triple[(slot+k) % 3]
            yield scale(wire, -t) if slot == 0 else wire

    delta = add(x, -v)
    # x + v + (X + V)/h = (1 + 1/h)(x + v) + 2z.
    span = total((x, v, scale(add(X, V), 1/h)))
    for i in (-1, 1):
        origin = add(mid, i*delta)
        for j in (-1, 1):
            f = add(origin, j*span)
            yield scale(f, Fraction(-i*j*t**3, 8)) if slot == 0 else f


def audit(gen, n):
    """Check every coefficient on independent margins and adjusted entries."""
    d = n//2
    old_adds = old_scales = 0
    for slot in range(3):
        tape, inputs, proxy = boundary_origin.interface(gen, d)
        start = len(tape.gates)
        edges = list(boundary_origin.boundary(d, slot, tape, *inputs))
        tape.close("boundary")
        terms = list(center(d, slot, tape, *inputs[:4], start))
        tape.close("center")
        if len(edges) != 26*d or len(terms) != 10:
            raise ArithmeticError("unexpected closing term count")
        if tape.totals["center"] != (20, 9 + 10*(slot == 0)):
            raise ArithmeticError("center gate count")
        tape.outputs = edges+terms
        expect = [triple[slot] for triple in gen._center(proxy)]
        got = tape.apply([gen._Form({i: 1}) for i in range(1, tape.n+1)])
        for k, (new, old) in enumerate(zip(got[-10:], expect, strict=True)):
            if new-old:
                raise ArithmeticError((n, slot, k, "changed center factor"))
            old_adds += len(old.numerators)-1
            old_scales += sum(abs(x) != old.denominator for x in old.numerators.values())

        if slot == 2:
            # Seed only the center outputs. The adjoint must flow back
            # through the four boundary wires and all their signs.
            data = [gen._Form({}) for _ in edges]+[gen._Form({i: 1}) for i in range(10)]
            dual = tape.transpose(data)
            for j, answer in enumerate(dual, 1):
                ref = gen._Form.sum(gen._Form({i: f.numerators[j]}, f.denominator)
                                    for i, f in enumerate(expect) if j in f.numerators)
                if answer-ref:
                    raise ArithmeticError((n, j, "changed center transpose"))

    if (old_adds, old_scales) != (78, 96) or saving(n) != 77:
        raise ArithmeticError("price relative to expanded center")
    return saving(n)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="local pinned LITA generator")
    parser.add_argument("sizes", type=int, nargs="*")
    args = parser.parse_args()
    generator = base.generator(args.source)
    for size in args.sizes or base.LITA:
        print(size, audit(generator, size), "operations saved")
