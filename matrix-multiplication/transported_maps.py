"""Retain partial margins through the real lift and change their common origin.

Compare with weighted_lita.py. The remaining maps are identical to T.
Run with a local --source to compare against the pinned generator.
"""
from itertools import combinations
from math import comb
from random import Random

import weighted_lita as base


def stages(n):
    table = base.stages(n)
    d = n//2
    table["margins"] = 3*(15*d+2), 3*(11*d+4)-8*d
    adds, scales = table["ordinary"]
    table["ordinary"] = adds-3*(2*d*(d-1)+comb(d, 2)-1), scales
    return table


def savings(n):
    d = n//2
    old = sum(map(sum, base.stages(n).values()))
    new = sum(map(sum, stages(n).values()))
    if old-new != 3*(4*d*d-18*d-4+2*d*(d-1)+comb(d, 2)-1)+8*d:
        raise ArithmeticError("map price")
    return old-new


def margins(tape, n, slot):
    d, t = n//2, n//2-2
    add, total, scale = tape.add, tape.total, tape.scale
    g, y, (partial, x, rho, c0, c1, csum) = base.coordinates(tape, n)
    # Only slot zero needs preweighted edges for the closing triangles.
    cache = {key: scale(v, -t) for key, v in y.items()
             if key[0] in (0, 3) and d in key[1:] and (slot == 0 or key[1] == key[2])}
    rows, cols, shifted = {}, {}, {}
    twice = scale(g, 2)
    common = total((csum, scale(c0[d], -t), -twice))
    for b in (0, 3):
        rows[b,d] = total([y[b,d,j] for j in range(d)]+[cache[b,d,d]])
        cols[b,d] = total([y[b,j,d] for j in range(d)]+[cache[b,d,d]])
        for i in range(d):
            raw = add(partial["r",b,i], scale(x[b,i,d], -t))
            z = add(raw, common)
            shifted[b,i] = add(z, scale(rho[i], -2)) if b == 0 else z
            rows[b,i] = add(shifted[b,i], twice)
            raw = add(partial["c",b,i], scale(x[b,d,i], -t))
            cols[b,i] = add(raw, scale(c0[i], 2) if b == 0 else scale(c1[i], -2))
    tape.close("margins")
    return g, y, rows, cols, cache, shifted


def ordinary(d, slot, tape, g, y, shifted, cols):
    """Form the two reversed-edge sums from one shared difference."""
    add, total = tape.add, tape.total
    u = [add(y[1,i,i], g) for i in range(d)]

    def cycle(x, z, w):
        for step in range(3):
            yield (x, z, w)[(step+slot) % 3]

    for l, r in combinations(range(d), 2):
        pairs = ((l, r), (r, l))
        forms, pi, first, second = {}, {}, {}, {}
        for i, j in pairs:
            a, b, c, f = (y[z,i,j] for z in range(4))
            forms[i,j] = add(a,c), add(a,b), add(c,f), add(b,f)
        for i, j in pairs:
            if (i, j) != (0, 1):
                pi[i,j] = total((y[1,i,j], y[2,j,i], -g))
                first[i,j] = total((forms[j,i][3], forms[i,j][0], u[i]))
        if (l, r) == (0, 1):
            second[r,l] = total((forms[l,r][1], forms[r,l][2], u[l]))
        else:
            delta = add(pi[r,l], -pi[l,r])
            second[r,l] = add(first[l,r], -delta)
            second[l,r] = add(first[r,l], delta)
        for i, j in pairs:
            ac, ab, cf, bf = forms[i,j]

            def double(b):
                return total((tape.scale(y[b,j,i], 2), -shifted[b,j], -cols[b,i]))

            yield from cycle(-cf, bf, double(3))
            if (i, j) != (0, 1):
                yield from cycle(cf, pi[i,j], first[i,j])
            yield from cycle(ac, double(0), ab)
            if (i, j) != (0, 1):
                yield from cycle(-ac, second[i,j], pi[i,j])


def axis(gen, n, slot, tape):
    d = n//2
    g, y, rows, cols, cache, shifted = margins(tape, n, slot)
    yield from base.triangles(d, slot, True, tape, y, cache)
    tape.close("triangles")
    yield from ordinary(d, slot, tape, g, y, shifted, cols)
    tape.close("ordinary")
    yield from base.closing_terms(gen, d, slot, tape, g, y, rows, cols)


def verify_small(gen, n):
    """Check all three real maps on dense inputs and transpose the third."""
    rng = Random(12000+n)
    args = [[rng.randrange(-5, 6) for _ in range(n*n)] for _ in range(3)]
    results = []
    for s in range(3):
        vals = base.circuit(gen, n, s, True).apply(args[s])
        tape = base.Tape(n*n)
        tape.outputs = list(axis(gen, n, s, tape))
        if vals != tape.apply(args[s]):
            raise ArithmeticError("different real coordinates")
        results.append(vals)
    x, y, _ = args
    got = tape.transpose([a*b for a, b in zip(*results[:2], strict=True)])
    expected = [sum(x[i*n+k]*y[k*n+j] for k in range(n)) for j in range(n) for i in range(n)]
    if got != expected:
        raise ArithmeticError("wrong matrix product")


def audit(gen, n):
    """Stream the gates. Only the short part before the triangles needs a tape."""
    class Count:
        def __init__(self):
            self.n = 0

        def append(self, gate):
            self.n += 1

        def __len__(self):
            return self.n

    d = n//2
    totals = {key: [0, 0] for key in stages(n)}
    for s in range(3):
        tape = base.Tape(n*n)
        tape.gates = Count()
        if sum(1 for _ in axis(gen, n, s, tape)) != base.LITA[n][0]:
            raise ArithmeticError("wrong rank")
        for name, pair in tape.totals.items():
            for i in (0, 1):
                totals[name][i] += pair[i]
    if {k: tuple(v) for k, v in totals.items()} != stages(n):
        raise ArithmeticError(f"stage mismatch at {n}: {totals}")

    # Compare both families of margins, including shifted rows, on an
    # exact dense integer fixture.
    tape = base.Tape(n*n)
    g, y, rows, cols, _, shifted = margins(tape, n, 0)
    tape.outputs = [g, *y.values(), *rows.values(), *cols.values(), *shifted.values()]
    rng = Random(978+n)
    args = [rng.randint(-10**6, 10**6) for _ in range(n*n)]
    old = base.Tape(n*n)
    g0, y0, r0, c0, _ = base.lift(old, n)
    old.outputs = [g0, *y0.values(), *(r0[key] for key in rows),
                   *(c0[key] for key in cols), *(old.add(r0[key], old.scale(g0, -2)) for key in shifted)]
    if tape.apply(args) != old.apply(args):
        raise ArithmeticError("wrong margins")

    # Compare the ordinary-edge forms symbolically in independent y and margin
    # variables. All three slots share the same cyclic order.
    from types import SimpleNamespace
    add = lambda x, y: x+y
    symbolic = SimpleNamespace(add=add, total=gen._Form.sum, scale=lambda x,c: x*c)
    def variable(key):
        return gen._Form({key: 1})
    g = variable("g")
    yy = {key: variable(key) for key in y}
    rr = {key: variable(("row", key)) for key in rows}
    cc = {key: variable(("col", key)) for key in cols}
    short = {key: rr[key]-2*g for key in shifted}
    before = base.ordinary(d, 0, symbolic, g, yy, rr, cc)
    after = ordinary(d, 0, symbolic, g, yy, short, cc)
    if any(a-b for a, b in zip(before, after, strict=True)):
        raise ArithmeticError("changed ordinary form")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="local pinned LITA generator")
    parser.add_argument("sizes", nargs="*", type=int)
    args = parser.parse_args()
    generator = base.generator(args.source)
    for size in args.sizes or base.LITA:
        audit(generator, size)
        if size <= 16:
            verify_small(generator, size)
        print(size, savings(size), "map operations saved")
