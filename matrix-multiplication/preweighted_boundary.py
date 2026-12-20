"""Carry the triangle weight through the LITA boundary and center.

saving(n) is incremental to boundary_origin, path_shear and center_origin.
Run with --source PATH to the pinned local generator. The check uses
actual margin and triangle wires, then verifies the closing factors on
independent variables. No other stage of the rank decomposition changes.
"""
from fractions import Fraction

import boundary_origin
import center_origin
import transported_maps
import weighted_lita as base


def saving(n):
    """Additional scalar operations saved at the square base n = 2D."""
    old = boundary_origin.stages(n)
    d = n//2
    before = sum(old["boundary"])+sum(old["center"])-center_origin.saving(n)
    after = (129*d+33)+(31*d+20)+59+30
    if before-after != 22*d+9:
        raise ArithmeticError("closing charge changed")
    return before-after


def cached_edges(tape, d, y, cache, start):
    """Read the scaled border wires immediately after triangle generation.

    start is the number of tape gates before entering weighted_lita.triangles.
    Its initial block scales the off-diagonal entries missing from cache.
    """
    scaled = dict(cache)
    end = start+4*d*d
    by_input = {x: tape.n+1+i for i, (x, other, c) in
                enumerate(tape.gates[start:end], start) if other is None and c == 2-d}
    for key, wire in y.items():
        _, i, j = key
        if d in (i, j) and i != j and key not in scaled:
            scaled[key] = by_input[wire]
    for key, wire in scaled.items():
        if tape.gates[wire-tape.n-1] != (y[key], None, 2-d):
            raise ArithmeticError((key, "missing scaled margin or edge"))
    if len(scaled) != 8*d+2:
        raise ArithmeticError("incomplete edge cache")
    return scaled


def first_center(d, tape, g, rows, cols, x, v, z):
    """x and v already carry -t, whereas z is the unscaled corner sum."""
    t = d-2
    h = Fraction(t+1, t+2)
    a = Fraction(t*t*(8*t*t+10*t+1), 3*(t+1)**2)
    add, scale, total = tape.add, tape.scale, tape.total
    hz = scale(z, -t*h)
    u = add(scale(g, Fraction(4*t**3, t+1)),
            scale(z, Fraction(t**3*(4*t*t+5*t+2), 3*(t+1))))

    def first(b, value):
        margin = add(rows[b, d], cols[b, d])
        return total((u, scale(value, a), scale(margin, Fraction(-t**3, t+1))))

    yield from (first(0, x), x, add(x, hz), -first(3, v), add(v, hz), v)
    # The last four factors have common magnitude t^3/8. Apply it to
    # the three shared forms instead of scaling each output.
    w = Fraction(t**3, 8)
    mid = add(scale(g, 3*w), scale(z, w*Fraction(2*t*t+t+1, 3*(t+2))))
    delta = scale(add(x, -v), -w/t)
    span = add(scale(add(x, v), -w*(1+1/h)/t), scale(z, 2*w))
    for i in (-1, 1):
        origin = add(mid, i*delta)
        for j in (-1, 1):
            yield -i*j*add(origin, j*span)


def closing(d, slot, tape, g, y, rows, cols, shifted, twice, u, cache=None):
    """Append the boundary and center after path_shear.ordinary.

    Supply cached_edges(...) in slot zero. Only the two closing rows,
    the shifted ordinary rows and the previously computed u and 2g
    wires are needed from the other stages.
    """
    start = len(tape.gates)
    add, scale, total = tape.add, tape.scale, tape.total
    t = d-2
    weight = -t if slot == 0 else 1
    edges = cache if slot == 0 else y

    def carry(wire):
        return scale(wire, weight)

    corner = add(y[2, d, d], g)
    line = scale(corner, Fraction(2*t*weight, t+2))
    r3 = add(carry(rows[3, d]), -line)
    r0 = carry(add(twice, -rows[0, d]))
    c0 = add(line, -carry(add(twice, cols[0, d])))
    c3 = carry(cols[3, d])
    origin = carry(g)
    alpha, beta = (add(origin, -edges[k, d, d]) for k in (0, 3))
    j = add(origin, scale(line, Fraction(-1, 2)))
    bias = add(line, scale(origin, -3))
    h0, h3 = (add(origin, scale(a, Fraction(-t, t+1))) for a in (alpha, beta))

    def cycle(a, b, c, factor):
        for k in range(3):
            wire = (a, b, c)[(slot+k) % 3]
            yield scale(wire, factor) if slot == 0 else wire

    for i in range(d):
        a, b, c, f = (edges[k, i, d] for k in range(4))
        ap, bp, cp, fp = (edges[k, d, i] for k in range(4))
        neg_b, pos_bp = scale(b, -2), scale(bp, 2)
        cf, bf = add(c, f), add(b, f)
        yield from cycle(total((r3, carry(cols[3, i]), neg_b)), cf, bf, 1)
        yield from cycle(total((r0, scale(ap, 2), -carry(cols[0, i]))),
                         add(a, b), add(a, c), 1)
        yield from cycle(total((carry(shifted[3, i]), c3, scale(f, -2))),
                         add(cp, fp), add(bp, fp), 1)
        yield from cycle(total((pos_bp, -carry(shifted[0, i]), c0)),
                         add(ap, bp), add(ap, cp), 1)

        h, p = add(f, origin), add(ap, origin)
        left, right = add(b, -p), add(p, -c)
        v, r = add(bp, -h), add(cp, -h)
        x, z = add(v, cf), add(r, bf)
        tail = total((pos_bp, -neg_b, bias, carry(u[i])))
        yield from cycle(x, left, total((tail, cp, -a)), 1)
        yield from cycle(z, total((tail, c, -fp)), v, -1)
        yield from cycle(add(left, scale(add(z, alpha), Fraction(t, 2))),
                         total((a, -bp, j)), right, -2)
        yield from cycle(add(v, scale(add(x, beta), Fraction(t, 2))),
                         r, total((fp, -b, j)), -2)
        for wire, sign in ((total((ap, a, h0)), -1), (total((fp, f, h3)), 1)):
            yield scale(wire, sign*(t+1)) if slot == 0 else wire
    tape.close("boundary")
    if slot == 0:
        yield from first_center(d, tape, g, rows, cols, -alpha, -beta, corner)
    else:
        yield from center_origin.center(d, slot, tape, g, y, rows, cols, start)
    tape.close("center")


def check_cache(n):
    """Only the first yield is needed to construct the actual weight cache."""
    d = n//2
    tape = base.Tape(n*n)
    _, y, _, _, cache, _ = transported_maps.margins(tape, n, 0)
    start = len(tape.gates)
    next(base.triangles(d, 0, True, tape, y, cache))
    return tuple(cached_edges(tape, d, y, cache, start))


def audit(gen, n):
    d = n//2
    keys = check_cache(n)
    for slot in range(3):
        tape, inputs, proxy = boundary_origin.interface(gen, d)
        # Recreate the verified input wires on independent formal entries.
        cache = {key: tape.scale(inputs[1][key], 2-d) for key in keys} if slot == 0 else None
        tape.close("old cache")
        tape.outputs = list(closing(d, slot, tape, *inputs, cache))
        if (tape.totals["boundary"] != (43*d+11, 19*d+10 if slot == 0 else 6*d+5)
                or tape.totals["center"] != ((19, 12) if slot == 0 else (20, 9))):
            raise ArithmeticError((n, slot, tape.totals))
        actual = tape.apply([gen._Form({i: 1}) for i in range(1, tape.n+1)])
        expect = [triple[slot] for family in (gen._boundary_edges, gen._center)
                  for triple in family(proxy)]
        if len(actual) != 26*d+10:
            raise ArithmeticError("closing length")
        for k, (x, y) in enumerate(zip(actual, expect, strict=True)):
            if x-y:
                raise ArithmeticError((n, slot, k, "closing factor"))
        if slot == 2:
            dual = tape.transpose([gen._Form({i: 1}) for i in range(len(expect))])
            columns = [[] for _ in dual]
            for k, row in enumerate(expect):
                for idx, v in row.numerators.items():
                    columns[idx-1].append(gen._Form({k: v}, row.denominator))
            if any(x-gen._Form.sum(column) for x, column in zip(dual, columns, strict=True)):
                raise ArithmeticError((n, "closing transpose"))
    return saving(n)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="local pinned LITA generator")
    parser.add_argument("sizes", type=int, nargs="*")
    args = parser.parse_args()
    generator = base.generator(args.source)
    for size in args.sizes or base.LITA:
        print(size, audit(generator, size), "additional operations saved")
