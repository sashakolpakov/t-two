"""Pay once for the shared origins of the 26 boundary terms per index.

The rank and the factors of the pinned LITA tensor stay fixed.  Starting
from transported_maps, retain the shifted ordinary rows, 2*g and the
diagonal sums u.  The two closing rows still use their original values.

Run with --source PATH pointing at the pinned LITA generator.  Verification
uses independent formal entries and margins, including a symbolic transpose.
"""
from fractions import Fraction

import transported_maps
import weighted_lita as base


def stages(n):
    if n not in base.LITA:
        raise ValueError("expected an even LITA size from 10 through 64")
    d = n//2
    table = transported_maps.stages(n)
    adds, scales = table["margins"]
    table["margins"] = adds-6*d, scales
    # Per forward slot, the constants cost 11 sums and 7 scales.
    # Each index costs 45 sums and 7 scales, plus 26 scales in slot 0.
    table["boundary"] = 3*(45*d+11), 3*(7*d+7)+26*d
    return table


def saving(n):
    """Reduction in real operations per scalar position at square base n."""
    new = stages(n)
    old = transported_maps.stages(n)
    delta = sum(sum(old[k])-sum(new[k]) for k in old)
    if delta != 178*(n//2)-54:
        raise ArithmeticError("boundary price mismatch")
    return delta


def boundary(d, slot, tape, g, y, rows, cols, shifted, twice, u):
    """Use unshifted edge entries and R' = R - 2g for ordinary rows."""
    add, scale, total = tape.add, tape.scale, tape.total
    t = d-2
    a0, c0, d0 = (y[b, d, d] for b in (0, 2, 3))
    line = scale(add(c0, g), Fraction(2*t, t+2))
    r3 = add(rows[3, d], -line)
    r0 = add(twice, -rows[0, d])
    c0_bias = total((line, -twice, -cols[0, d]))
    alpha, beta = add(g, -a0), add(g, -d0)
    j = add(g, scale(line, Fraction(-1, 2)))
    bias = add(line, scale(g, -3))
    h0, h3 = (scale(add(scale(f, t), g), Fraction(1, t+1)) for f in (a0, d0))

    def cycle(a, b, c, weight):
        for step in range(3):
            wire = (a, b, c)[(slot+step) % 3]
            yield scale(wire, weight) if slot == 0 else wire

    for i in range(d):
        a, b, c, f = (y[k, i, d] for k in range(4))
        ap, bp, cp, fp = (y[k, d, i] for k in range(4))
        yield from cycle(total((r3, cols[3, i], scale(b, -2))),
                         add(c, f), add(b, f), -t)
        yield from cycle(total((r0, scale(ap, 2), -cols[0, i])),
                         add(a, b), add(a, c), -t)
        yield from cycle(total((shifted[3, i], cols[3, d], scale(f, -2))),
                         add(cp, fp), add(bp, fp), -t)
        yield from cycle(total((scale(bp, 2), -shifted[0, i], c0_bias)),
                         add(ap, bp), add(ap, cp), -t)

        # The simultaneous shift by f cancels in the sums x, z and the
        # tail.  Only the shared origin h is needed for the two differences.
        h, p = add(f, g), add(ap, g)
        x, z = total((bp, c, -g)), total((cp, b, -g))
        left, right = add(b, -p), add(p, -c)
        v, r = add(bp, -h), add(cp, -h)
        tail = total((scale(add(bp, b), 2), bias, u[i]))
        yield from cycle(x, left, total((tail, cp, -a)), -t)
        yield from cycle(z, total((tail, c, -fp)), v, t)
        yield from cycle(add(left, scale(add(z, alpha), Fraction(t, 2))),
                         total((a, -bp, j)), right, 2*t)
        yield from cycle(add(v, scale(add(x, beta), Fraction(t, 2))),
                         r, total((fp, -b, j)), 2*t)
        for wire, sign in ((total((ap, a, h0)), 1), (total((fp, f, h3)), -1)):
            yield scale(wire, sign*t*(t+1)) if slot == 0 else wire


def check_margins(gen, n, slot):
    """Check the specific deleted gates and the two families of reused wires."""
    d = n//2
    tape = base.Tape(n*n)
    g, y, rows, cols, _, shifted = transported_maps.margins(tape, n, slot)
    def gate(wire):
        return tape.gates[wire-tape.n-1]

    twice = gate(rows[0, 0])[1]
    if gate(twice) != (g, None, 2):
        raise ArithmeticError("missing shared 2g")
    removed = {rows[key] for key in shifted}
    if len(removed) != 2*d or any(gate(rows[k]) != (v, twice, None)
                                  for k, v in shifted.items()):
        raise ArithmeticError("row restorations")
    # The old center only reads closing margins.  The triangles and
    # ordinary forms take no unshifted rows as arguments.
    start = len(tape.gates)
    old = list(base.closing_terms(gen, d, slot, tape, g, y, rows, cols))
    stop = start+sum(tape.totals["boundary"])
    if len(old) != 26*d+10 or any(abs(v) in removed for v in old[26*d:]):
        raise ArithmeticError("center outputs")
    for region in (tape.gates[:start], tape.gates[stop:]):
        if any(abs(w) in removed for x, z, _ in region for w in (x, z) if w):
            raise ArithmeticError("restored row is needed outside the boundary")
    start = len(tape.gates)
    next(transported_maps.ordinary(d, slot, tape, g, y, shifted, cols))
    if tape.gates[start:start+d] != [(y[1, i, i], g, None) for i in range(d)]:
        raise ArithmeticError("missing ordinary diagonal sums")
    return tape.totals


def interface(gen, d):
    """Independent variables for every edge, diagonal, corner and margin."""
    from itertools import count
    ids = count(1)
    g = next(ids)
    y = {(b, i, j): next(ids) for b in range(4) for h in range(d)
         for i, j in ((h, d), (d, h))}
    y.update({(1, i, i): next(ids) for i in range(d)})
    y.update({(b, d, d): next(ids) for b in (0, 2, 3)})
    rows = {(b, d): next(ids) for b in (0, 3)}
    cols = {(b, i): next(ids) for b in (0, 3) for i in range(d+1)}
    short = {(b, i): next(ids) for b in (0, 3) for i in range(d)}
    tape = base.Tape(next(ids)-1)
    twice = tape.scale(g, 2)
    u = [tape.add(y[1, i, i], g) for i in range(d)]
    tape.close("reused")

    def sym(w):
        return gen._Form({w: 1})

    proxy = object.__new__(gen._Lift)
    proxy.D, proxy.t, proxy.g = d, d-2, sym(g)
    proxy.entry = lambda b, i, j: sym(y[b, i, j])
    proxy.rows = {b: [sym(short[b, i])+2*proxy.g for i in range(d)]
                  + [sym(rows[b, d])] for b in (0, 3)}
    proxy.columns = {b: [sym(cols[b, i]) for i in range(d+1)] for b in (0, 3)}
    return tape, (g, y, rows, cols, short, twice, u), proxy


def check_boundary(gen, n, slot):
    d = n//2
    tape, inputs, proxy = interface(gen, d)
    tape.outputs = list(boundary(d, slot, tape, *inputs))
    tape.close("boundary")
    if len(tape.outputs) != 26*d or tape.totals["reused"] != (d, 1):
        raise ArithmeticError("boundary dimensions")
    expected = [triple[slot] for triple in gen._boundary_edges(proxy)]
    actual = tape.apply([gen._Form({i: 1}) for i in range(1, tape.n+1)])
    for i, (f, ref) in enumerate(zip(actual, expected, strict=True)):
        if f-ref:
            raise ArithmeticError((n, slot, i, "changed forward factor"))
    if slot == 2:
        # Form each column from the original rows and compare to the actual
        # reverse circuit. Tape.transpose checks the additions and scales.
        dual = tape.transpose([gen._Form({i: 1}) for i in range(26*d)])
        columns = [[] for _ in dual]
        for i, row in enumerate(expected):
            for wire, value in row.numerators.items():
                columns[wire-1].append(gen._Form({i: value}, row.denominator))
        for i, (f, col) in enumerate(zip(dual, columns, strict=True)):
            if f-gen._Form.sum(col):
                raise ArithmeticError((n, i, "changed transpose"))
    return tape.totals["boundary"]


def audit(gen, n):
    old, new = transported_maps.stages(n), stages(n)
    parts = [check_margins(gen, n, s) for s in range(3)]
    for key in ("margins", "boundary", "center"):
        if tuple(map(sum, zip(*(p[key] for p in parts), strict=True))) != old[key]:
            raise ArithmeticError((n, key, "original price"))
    counts = [check_boundary(gen, n, s) for s in range(3)]
    if tuple(map(sum, zip(*counts, strict=True))) != new["boundary"]:
        raise ArithmeticError((n, "new boundary price"))
    # The full multiplication still uses every test input and the same
    # rank, so the rank - n^2 correction to the transpose is unchanged.
    if gen.lita_rank(n) != base.LITA[n][0]:
        raise ArithmeticError("rank")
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
