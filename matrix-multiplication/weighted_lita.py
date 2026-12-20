"""Signed linear circuits and rank-one rescaling for the pinned LITA generator.

The counting functions use only integers. With --verify, construct the three
maps as addition/scale tapes, transpose the third and check exact products.
The optional generator source is hash-pinned as in lita_factored.py.
"""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations
from math import comb
from pathlib import Path
from types import ModuleType

from practical_bases import LITA

URL = ("https://raw.githubusercontent.com/khoruzhii/lita/"
       "1486ce42b393f689f509ecd79717f8bc98a9d57b/scripts/lita.py")
DIGEST = "a0c08a59711df85cfb0e84289d5f940bad6c88dcfc27d399c227429279b75c35"


def stages(n, move=True):
    """Additions and fixed nonunit scales across three *forward* linear maps."""
    if n not in LITA:
        raise ValueError("expected one of the 28 even bases from 10 through 64")
    d = n//2
    tri = 16*comb(d+1, 3)
    return {
        "lift": (3*(8*d*d+4*d+3), 3*(4*d+4)),
        "entries": (3*(6*(d+1)**2-4*d-2), 0),
        "margins": (12*d*(d+1), 12*d+6),
        "triangles": (6*tri, 4*d*d if move else 8*d*(d-1)),
        "ordinary": (3*(16*d*(d-1)+d-6), 6*d*(d-1)),
        "boundary": (198*d, 156*d),
        "center": (78, 96),
    }


def counts(n, move=True):
    """Price with the third map transposed."""
    r = LITA[n][0]
    a, s = map(sum, zip(*stages(n, move).values()))
    d = n//2
    if a+r-n*n != 96*comb(d+1, 3)+r+98*d*d+201*d+81:
        raise ArithmeticError("addition polynomial mismatch")
    if s != 10*d*d+174*d+114+(0 if move else 4*d*(d-2)):
        raise ArithmeticError("scale polynomial mismatch")
    return r, a+r-n*n, s


def generator(path):
    if path:
        data = Path(path).read_bytes()
    else:
        from urllib.request import urlopen
        with urlopen(URL, timeout=30) as response:
            data = response.read()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("wrong LITA generator revision")
    # The sparse-axis packaging code uses NumPy. Its formula definitions do not.
    source = data.decode().split("class SparseAxis:")[0].replace("import numpy as np", "")
    gen = ModuleType("pinned_lita_formulas")
    exec(compile(source, URL, "exec"), vars(gen))
    return gen


class Tape:
    """Wire indices start at 1. Negative indices encode free signs."""

    def __init__(self, inputs):
        self.n = inputs
        self.gates = []
        self.scales = 0
        self.totals = {}

    def add(self, x, y):
        self.gates.append((x, y, None))
        return self.n+len(self.gates)

    def total(self, xs):
        it = iter(xs)
        z = next(it)
        for x in it:
            z = self.add(z, x)
        return z

    def scale(self, x, c):
        if abs(c) == 1:
            return x if c > 0 else -x
        if not c:
            raise ValueError("unexpected zero coefficient")
        self.scales += 1
        self.gates.append((x, None, c))
        return self.n+len(self.gates)

    def close(self, stage):
        a, s = map(sum, zip(*self.totals.values())) if self.totals else (0, 0)
        self.totals[stage] = len(self.gates)-self.scales-a, self.scales-s

    @staticmethod
    def read(v, j):
        return v[j] if j > 0 else -v[-j]

    def apply(self, data):
        if len(data) != self.n:
            raise ValueError("wrong input size")
        v = [0, *data]
        for x, y, c in self.gates:
            a = self.read(v, x)
            v.append(a+self.read(v, y) if y is not None else a*c)
        return [self.read(v, j) for j in self.outputs]

    def transpose(self, data):
        # Missing contributions are represented by None, independent of
        # numerical zero. Unused nodes can be deleted before transposition.
        v = [None]*(self.n+len(self.gates)+1)
        sums = scales = 0

        def push(j, x):
            nonlocal sums
            if j < 0:
                j, x = -j, -x
            if v[j] is None:
                v[j] = x
            else:
                v[j] += x
                sums += 1

        for j, x in zip(self.outputs, data, strict=True):
            push(j, x)
        for j in range(len(self.gates)-1, -1, -1):
            x, y, c = self.gates[j]
            z = v[self.n+1+j]
            if z is None:
                continue
            if y is None:
                scales += 1
                push(x, z*c)
            else:
                push(x, z)
                push(y, z)
        if (scales > self.scales or sums > len(self.gates)-self.scales+len(data)-self.n
                or None in v[1:self.n+1]):
            raise ArithmeticError("invalid transpose charge")
        return v[1:self.n+1]


def coordinates(tape, n):
    """Adjusted coordinates and four sets of partial sums of the signed input."""
    d = n//2
    t = d-2
    add, total, scale = tape.add, tape.total, tape.scale
    x = {}
    for b in range(4):
        a, c = divmod(b, 2)
        for i in range(d):
            for j in range(d):
                x[b,i,j] = (1-2*c)*((a*d+i)*n+c*d+j+1)
    partial = {}
    for a in range(2):
        b = 3*a
        for i in range(d):
            row = partial["r", b, i] = total(x[b,i,j] for j in range(d))
            col = partial["c", b, i] = total(x[b,j,i] for j in range(d))
            row = add(row, total(x[b ^ 1,i,j] for j in range(d)))
            col = add(col, total(x[b ^ 2,j,i] for j in range(d)))
            x[2*a,i,d] = x[2*a+1,i,d] = scale(row, Fraction(1, 2*t))
            x[a,d,i] = x[2+a,d,i] = scale(col, Fraction(1, 2*t))
    corner = scale(total(x[b,i,d] for b in (0, 2) for i in range(d)), Fraction(1, 2*t))
    for b in range(4):
        x[b,d,d] = corner
    g = scale(total((x[0,0,0], x[1,0,1], x[2,1,0], x[3,1,1])), Fraction(1, 3))
    rho = [add(x[0,i,i], x[2,i,i]) for i in range(d)]
    rho.append(scale(total(rho), Fraction(1, t)))
    c0 = [add(x[2,i,i], g) for i in range(d)]
    c1 = [add(x[3,i,i], -g) for i in range(d)]
    csum = total(c0)
    closing = scale(add(csum, total(c1)), Fraction(1, t))
    c1.append(total((-g, -corner, -rho[d])))
    c0.append(add(closing, -c1[d]))
    tape.close("lift")

    y = {}
    ix = range(d+1)
    for i in ix:
        for j in ix:
            diag = i == j < d
            y[0,i,j] = g if diag else total((x[0,i,j], -rho[i], c0[j]))
            y[1,i,j] = -g if i == j == d else total((x[1,i,j], rho[i], c1[j]))
            y[2,i,j] = -g if diag else add(x[2,i,j], -c0[j])
            y[3,i,j] = g if diag else add(x[3,i,j], -c1[j])
    tape.close("entries")

    return g, y, (partial, x, rho, c0, c1, csum)


def lift(tape, n):
    """Shared margins of the signed input, then the adjusted coordinates."""
    g, y, _ = coordinates(tape, n)
    d = n//2
    t = d-2
    total, scale = tape.total, tape.scale
    ix = range(d+1)
    # Row and column totals share each weighted corner. The other scaled
    # wires remain available for triangles, identically in both schedules.
    cache = {key: scale(v, -t) for key, v in y.items()
             if key[0] in (0, 3) and d in key[1:]}
    rows = {(b,i): total([y[b,i,j] for j in range(d)]+[cache[b,i,d]])
            for b in (0,3) for i in ix}
    cols = {(b,i): total([y[b,j,i] for j in range(d)]+[cache[b,d,i]])
            for b in (0,3) for i in ix}
    tape.close("margins")
    return g, y, rows, cols, cache


def triangles(d, slot, move, tape, y, cache=None):
    """Move the closing weight to the left factor and distribute it to wires."""
    add = tape.total
    weighted = {}
    if move and slot == 0:
        weighted = {key: cache[key] if key in cache else tape.scale(v, 2-d)
                    for key, v in y.items() if key[1] != key[2]}
    for vertices in combinations(range(d+1), 3):
        exceptional = vertices[-1] == d
        entries = weighted if weighted and exceptional else y
        for i, j, k in permutations(vertices):
            index = (i, j, k)[slot]
            for b, a, c, sign in ((0, 2, 1, 1), (3, 1, 2, -1)):
                factor = sign if slot == 2 else 1
                if not move and index == d:
                    factor *= 2-d
                if i < j < k or i > j > k:
                    f = add((entries[b,i,j], entries[b,j,k], entries[b,k,i]))
                    yield tape.scale(f, factor)
                u, v, w = ((j,k,i), (i,j,k), (k,i,j))[slot]
                f = add((entries[a,u,v], entries[c,v,w], -entries[b,w,u]))
                yield tape.scale(f, factor)


def ordinary(d, slot, tape, g, y, rows, cols):
    add, total = tape.add, tape.total
    u = [add(y[1,i,i], g) for i in range(d)]
    pairs = {}
    for i, j in permutations(range(d), 2):
        a, b, c, f = (y[z,i,j] for z in range(4))
        pairs[i,j] = add(a,c), add(a,b), add(c,f), add(b,f)
    for left, right in combinations(range(d), 2):
        for i, j in ((left, right), (right, left)):
            ac, ab, cf, bf = pairs[i,j]
            _, abp, _, bfp = pairs[j,i]
            def double(b):
                return total((tape.scale(add(y[b,j,i], g), 2), -rows[b,j], -cols[b,i]))
            h3, h0 = double(3), double(0)

            def cycle(x, z, w):
                for k in range(3):
                    yield (x, z, w)[(slot+k) % 3]

            yield from cycle(-cf, bf, h3)
            if (i,j) != (0,1):
                pi = total((y[1,i,j], y[2,j,i], -g))
                yield from cycle(cf, pi, total((bfp, ac, u[i])))
            yield from cycle(ac, h0, ab)
            if (i,j) != (0,1):
                yield from cycle(-ac, total((abp, cf, u[j])), pi)


def axis(gen, n, slot, move, tape):
    d = n//2
    g, y, rows, cols, cache = lift(tape, n)
    yield from triangles(d, slot, move, tape, y, cache)
    tape.close("triangles")
    yield from ordinary(d, slot, tape, g, y, rows, cols)
    tape.close("ordinary")
    yield from closing_terms(gen, d, slot, tape, g, y, rows, cols)


def closing_terms(gen, d, slot, tape, g, y, rows, cols):
    # Keep the original last two groups. Expand only their short forms
    # in the coordinates already computed, without materializing dense maps.
    form = lambda j: gen._Form({abs(j): 1 if j > 0 else -1})
    proxy = object.__new__(gen._Lift)
    proxy.D, proxy.t, proxy.g = d, d-2, form(g)
    proxy.entry = lambda b, i, j: form(y[b,i,j])
    for name, values in (("rows", rows), ("columns", cols)):
        setattr(proxy, name, {b: [form(values[b,i]) for i in range(d+1)] for b in (0,3)})
    for stage in ("boundary", "center"):
        terms = gen._boundary_edges if stage == "boundary" else gen._center
        for triple in terms(proxy):
            f = triple[slot]
            yield tape.total(
                tape.scale(wire, Fraction(a, f.denominator)) for wire, a in f.numerators.items())
        tape.close(stage)


def circuit(gen, n, slot, move):
    tape = Tape(n*n)
    tape.outputs = list(axis(gen, n, slot, move, tape))
    if len(tape.outputs) != LITA[n][0]:
        raise ArithmeticError("wrong number of products")
    return tape


def incidence(d):
    """Verify the capacities used by the two restricted optimality proofs."""
    side = d+1

    class Probe:
        total = tuple

        @staticmethod
        def scale(row, factor):
            return row, abs(factor) != 1

    class Entries:
        def __getitem__(self, key):
            b, i, j = key
            return 1 + (b*side+i)*side+j

    for slot in range(3):
        uses, pure, native = Counter(), Counter(), Counter()
        for row, scaled in triangles(d, slot, False, Probe, Entries()):
            keys = [(v//(side*side), v//side % side, v % side)
                    for v in (abs(k)-1 for k in row)]
            ordinary = [key for key in keys if d not in key[1:]]
            if len(ordinary) == 3:
                if scaled:
                    raise ArithmeticError("unexpected weight")
                continue
            if len(ordinary) != 1:
                raise ArithmeticError("wrong triangle incidence")
            edge, = ordinary
            if scaled:
                native[edge] += 1
            uses.update(keys)
            same = len({key[0] for key in keys}) == 1
            if same:
                pure[edge] += 1
            # Units are 1/(2*(d-1)). Each form must collect d units.
            credit = d-1
            if edge[0] in (0, 3):
                credit += 1 if same else -1
            credit += sum(b in (1, 2) and d in (i, j) for b, i, j in keys)
            if credit != d:
                raise ArithmeticError("wrong charge in triangle lower bound")
        if len(uses) != 4*d*(d+1) or max(native.values()) != 1:
            raise ArithmeticError("missing edge or reusable native scale")
        for key, multiplicity in uses.items():
            b, i, j = key
            if multiplicity != (2*(d-1) if d in (i,j) else 2):
                raise ArithmeticError("edge multiplicity differs from the lower bound")
            if d not in (i,j) and pure[key] != int(b in (0,3)):
                raise ArithmeticError("wrong pure/mixed sharing")


def check_stages(gen, n):
    """Recount all forward gates without storing a circuit or numerical matrices."""
    class Wires:
        def __init__(self):
            self.count = 0

        def __len__(self):
            return self.count

        def append(self, gate):
            self.count += 1

    for move in (False, True):
        observed = {name: [0, 0] for name in stages(n)}
        for slot in range(3):
            tape = Tape(n*n)
            tape.gates = Wires()
            outputs = sum(1 for _ in axis(gen, n, slot, move, tape))
            if outputs != LITA[n][0]:
                raise ArithmeticError("wrong rank in streamed circuit")
            for name, pair in tape.totals.items():
                for j in (0, 1):
                    observed[name][j] += pair[j]
        if {k:tuple(v) for k, v in observed.items()} != stages(n, move):
            raise ArithmeticError(f"stage count mismatch at {n}")


def verify_coordinates(gen, n):
    """Symbolically compare the shared lift to the pinned generator."""
    base = gen._Lift(n)
    d = n//2
    tape = Tape(n*n)
    g, y, rows, cols, cache = lift(tape, n)
    expected = [base.g]
    tape.outputs = [g]
    for key, wire in y.items():
        expected.append(base.entry(*key))
        tape.outputs.append(wire)
    for values, ref in ((rows, base.rows), (cols, base.columns)):
        for (b,i), wire in values.items():
            expected.append(ref[b][i])
            tape.outputs.append(wire)
    values = tape.apply([gen._Form({j: 1}) for j in range(n*n)])
    if any(a-b for a,b in zip(values, expected, strict=True)):
        raise ArithmeticError("lift differs from pinned source")
    if base.entry(1,0,1)+base.entry(2,1,0)-base.g:
        raise ArithmeticError("special edge condition failed")


def verify_terms(gen, n):
    """Compare coefficient vectors in independent adjusted coordinates."""
    from types import SimpleNamespace

    d = n//2
    ix = range(d+1)
    symbolic = SimpleNamespace(add=lambda a,b: a+b, total=gen._Form.sum, scale=lambda x,c: x*c)
    proxy = object.__new__(gen._Lift)
    g = gen._Form({"g": 1})
    y = {(b,i,j): gen._Form({(b,i,j): 1}) for b in range(4) for i in ix for j in ix}
    y[1,0,1] = g-y[2,1,0]
    rows = {(b,i): gen._Form({("r",b,i): 1}) for b in (0,3) for i in ix}
    cols = {(b,i): gen._Form({("c",b,i): 1}) for b in (0,3) for i in ix}
    proxy.D, proxy.t, proxy.g = d, d-2, g
    proxy.entry = lambda b, i, j: y[b,i,j]
    proxy.rows = {b:[rows[b,i] for i in ix] for b in (0,3)}
    proxy.columns = {b:[cols[b,i] for i in ix] for b in (0,3)}

    for builder, axes in (
        (gen._triangles, [triangles(d,s,False,symbolic,y) for s in range(3)]),
        (gen._ordinary_edges, [ordinary(d,s,symbolic,g,y,rows,cols) for s in range(3)])
    ):
        for reference, actual in zip(builder(proxy), zip(*axes, strict=True), strict=True):
            if any(a-b for a,b in zip(reference, actual, strict=True)):
                raise ArithmeticError(f"changed short form in {builder.__name__}")


def verify(gen, n, move):
    """Check the exact signed tape on a dense integer product."""
    from random import Random
    rng = Random(n+3381)
    x, y, z = ([rng.randrange(-4,5) for _ in range(n*n)] for _ in range(3))
    probes = (x, y, z)
    observed = {stage: [0, 0] for stage in stages(n)}
    vals = []
    for s in range(3):
        tape = circuit(gen, n, s, move)
        vals.append(tape.apply(probes[s]))
        for name, costs in tape.totals.items():
            for j, price in enumerate(costs):
                observed[name][j] += price
    if {k:tuple(v) for k,v in observed.items()} != stages(n, move):
        raise ArithmeticError(f"unexpected operations at {n}: {observed}")

    # Only the input pair is multiplied. The third probe checks its forward
    # map and the corresponding adjoint identity independently.
    got = tape.transpose([a*b for a,b in zip(*vals[:2])])
    expected = [sum(x[n*i+k]*y[n*k+j] for k in range(n)) for j in range(n) for i in range(n)]
    if expected != got:
        raise ArithmeticError("wrong reconstructed product")
    if sum(a*b*c for a,b,c in zip(*vals)) != sum(a*b for a,b in zip(z,got)):
        raise ArithmeticError("wrong transposition")
    return vals


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="test exact products against the pinned source")
    parser.add_argument("--audit", action="store_true", help="stream all stage counts, default all bases")
    parser.add_argument("--source", help="local copy of the hash-pinned generator")
    parser.add_argument("sizes", nargs="*", type=int)
    args = parser.parse_args()
    gen = generator(args.source) if args.verify or args.audit else None
    if args.verify and args.audit:
        parser.error("choose either --verify for dense fixtures or --audit for streaming")
    for n in args.sizes or (LITA if args.audit else (10, 16)):
        print(n, "original", LITA[n], "shared", counts(n, False), "moved", counts(n))
        incidence(n//2)
        if args.audit:
            check_stages(gen, n)
            print(n, "incidences and both stage counts exact")
        if args.verify:
            verify_coordinates(gen, n)
            verify_terms(gen, n)
            plain = verify(gen, n, False)
            moved = verify(gen, n, True)
            for a, b in zip(zip(*plain), zip(*moved), strict=True):
                if a[0]*a[1]*a[2] != b[0]*b[1]*b[2]:
                    raise ArithmeticError("reweighting changed a tensor summand")
            print(n, "all", n*n, "entries and", len(plain[0]), "term values exact")
