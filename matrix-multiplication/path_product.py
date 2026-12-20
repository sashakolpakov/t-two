"""Execute a sheared order-10 base with shared order-two child maps.

Run with --source PATH to the pinned local LITA generator. All arithmetic
is exact. The three rotations occur together in each dense matrix product.
"""
from bisect import bisect_left
from itertools import combinations, permutations, product
from random import Random
from types import SimpleNamespace

import boundary_origin
import path_shear
import transported
import transported_maps
import weighted_lita as base


N = 10
RANK = base.LITA[N][0]
PATHS = path_shear.paths(N)


class Scalar:
    """Count executed real operations, including operations on padded zeros."""
    __slots__ = ("value",)
    adds = scales = products = 0

    def __init__(self, value):
        self.value = value

    def __neg__(self):
        return Scalar(-self.value)

    def __add__(self, other):
        Scalar.adds += 1
        return Scalar(self.value + other.value)

    def __mul__(self, other):
        if isinstance(other, Scalar):
            Scalar.products += 1
            return Scalar(self.value * other.value)
        Scalar.scales += 1
        return Scalar(self.value * other)


def outer(gen, slot):
    d = N//2
    tape = base.Tape(N*N)
    g, y, rows, cols, cache, short = transported_maps.margins(tape, N, slot)
    twice = tape.gates[rows[0, 0]-tape.n-1][1]
    outputs = list(base.triangles(d, slot, True, tape, y, cache))
    offset = len(outputs)
    tape.close("triangles")
    start = tape.n+len(tape.gates)+1
    outputs.extend(path_shear.ordinary(d, slot, tape, g, y, short, cols))
    stop = len(outputs)
    tape.close("ordinary")
    u = range(start, start+d)
    if any(tape.gates[w-tape.n-1] != (y[1, i, i], g, None) for i, w in enumerate(u)):
        raise ArithmeticError("diagonal wires")
    outputs.extend(boundary_origin.boundary(d, slot, tape, g, y, rows, cols, short, twice, u))
    # Use the original center expansion after the new boundary.
    center = SimpleNamespace(_Form=gen._Form, _Lift=gen._Lift, _center=gen._center,
                             _boundary_edges=lambda lift: ())
    outputs.extend(base.closing_terms(center, d, slot, tape, g, y, rows, cols))

    # Delete the unused ordinary row restorations and renumber all later wires.
    drop = sorted(rows[key] for key in short)

    def wire(i):
        if abs(i) in drop:
            raise ArithmeticError("read of a deleted row")
        return (1 if i > 0 else -1)*(abs(i)-bisect_left(drop, abs(i)))

    tape.gates = [(wire(a), None if b is None else wire(b), c)
                  for i, (a, b, c) in enumerate(tape.gates, tape.n+1) if i not in drop]
    adds, scales = tape.totals["margins"]
    tape.totals["margins"] = adds-len(drop), scales
    tape.outputs = list(map(wire, outputs))
    if len(outputs) != RANK or len(drop) != 2*d:
        raise ArithmeticError("outer dimensions")
    return tape, offset, stop


def share(axes):
    """Keep one wire per signed pair per slot and retain a map to every term."""
    tapes, offsets, ends = zip(*axes, strict=True)
    at = offsets[0]
    aliases = [{}, {}, {}]
    seen = set()
    rotations = [0, 0, 0]
    directions = (p for pair in combinations(range(N//2), 2) for p in permutations(pair))
    for direction in directions:
        if direction == (0, 1):
            at += 6
            continue
        for k in range(3):
            l = (k+1) % 3
            path = (at+k, at+3+k, at+9+l, at+6+l)
            if seen.intersection(path):
                raise ArithmeticError("overlapping paths")
            seen.update(path)
            rotations[k] += 1
            for edge, sign in enumerate((-1, 1, -1)):
                slot = (edge-k) % 3
                i, j = path[edge:edge+2]
                wires = tapes[slot].outputs
                if wires[j] != sign*wires[i]:
                    raise ArithmeticError((slot, i, j, "missing signed common wire"))
                aliases[slot][j] = i, sign
        at += 12
    if len(set(offsets)) != 1 or set(ends) != {at} or rotations != [PATHS//3]*3:
        raise ArithmeticError("ordinary path coverage")
    result = []
    for tape, alias in zip(tapes, aliases, strict=True):
        keep = [i for i in range(RANK) if i not in alias]
        if len(keep) != RANK-PATHS:
            raise ArithmeticError("wrong number of shared rows")
        tape.outputs = [tape.outputs[i] for i in keep]
        index = {i: j for j, i in enumerate(keep)}
        result.append([(index[i], sign) for i, sign in
                       (alias.get(j, (j, 1)) for j in range(RANK))])
    return tapes, result


def binary(slot):
    """Separate the external basis and the internal seven-direction circuit."""
    ext, inner = base.Tape(4), base.Tape(4)
    core, outputs = transported.factor(slot, ext)
    refs = {wire: i for i, wire in enumerate(core, 1)}

    def read(wire):
        return refs[wire] if wire > 0 else -refs[-wire]

    for i, (x, y, _) in enumerate(ext.gates[1:], 6):
        refs[i] = inner.add(read(x), read(y))
    ext.gates = ext.gates[:1]
    ext.outputs, inner.outputs = core, [read(w) for w in outputs]
    return ext, inner


def columns(fn, blocks):
    return list(zip(*(fn(x) for x in zip(*blocks, strict=True)), strict=True))


def chunks(fn, block, step):
    return [y for i in range(0, len(block), step) for y in fn(block[i:i+step])]


def check(gen, u, moved):
    """Order N times u with binary subblocks of side v, optionally padded."""
    v, n = (u+1)//2, N*u
    if moved and u != 2*v:
        raise ValueError("transported exterior uses full child blocks")
    axes = [outer(gen, s) for s in range(3)]
    maps = sum(len(t.gates) for t, _, _ in axes)+RANK-N*N
    expected = sum(map(sum, transported_maps.stages(N).values()))+RANK-N*N
    if maps != expected-boundary_origin.saving(N)-path_shear.saving(N):
        raise ArithmeticError("joint outer maps")
    tapes, refs = share(axes)
    rng = Random(17000+u)
    x, y = [[rng.randint(-9, 9) for _ in range(n*n)] for _ in range(2)]
    target = [sum(x[i*n+k]*y[k*n+j] for k in range(n))
              for i, j in product(range(n), repeat=2)]
    # Lane-major order, then the four quadrants of the padded child.
    layout = [(i+v*p, j+v*q) for i, j in product(range(v), repeat=2)
              for p, q in product(range(2), repeat=2)]
    Scalar.adds = Scalar.products = Scalar.scales = 0

    def encode(slot, data):
        ext, inner = binary(slot)
        blocks = [[Scalar(data[(p*u+i)*n+q*u+j]) for i, j in product(range(u), repeat=2)]
                  for p, q in product(range(N), repeat=2)]
        if not moved:
            blocks = columns(tapes[slot].apply, blocks)
        blocks = [chunks(ext.apply, [b[i*u+j] if i < u and j < u else Scalar(0)
                                     for i, j in layout], 4) for b in blocks]
        if moved:
            blocks = columns(tapes[slot].apply, blocks)
        return [chunks(inner.apply, b, 4) for b in blocks]

    a, b = encode(0, x), encode(1, y)
    groups = [[] for _ in tapes[2].outputs]
    for term, (index, sign) in enumerate(refs[2]):
        groups[index].append((term, sign))
    if sum(len(group) == 2 for group in groups) != PATHS:
        raise ArithmeticError("incomplete test pairs")

    def products(term, sign):
        i, s = refs[0][term]
        j, t = refs[1][term]
        result = [a[i][7*(p*v+h)+k]*b[j][7*(h*v+q)+k]
                  for p, q in product(range(v), repeat=2) for k in range(7) for h in range(v)]
        return result if sign*s*t == 1 else [-x for x in result]

    ext, inner = binary(2)
    blocks = []
    for members in groups:
        raw = products(*members[0])
        if len(members) == 2:
            other = products(*members[1])
            raw = [p+q for p, q in zip(raw, other, strict=True)]
        # Merge before the dot sums and the seven-product decoder.
        dots = [sum(raw[i+1:i+v], raw[i]) for i in range(0, len(raw), v)]
        blocks.append(chunks(inner.transpose, dots, 7))

    def test(blocks):
        before = Scalar.adds + Scalar.scales
        out = columns(tapes[2].transpose, blocks)
        independent = (len(tapes[2].gates)+RANK-N*N)*u*u
        if independent-(Scalar.adds+Scalar.scales-before) != PATHS*u*u:
            raise ArithmeticError("test-edge rebate")
        return out

    if moved:
        blocks = test(blocks)
    order = [layout.index(ij) for ij in product(range(u), repeat=2)]
    blocks = [[row[j] for j in order] for row in (chunks(ext.transpose, b, 4) for b in blocks)]
    if not moved:
        blocks = test(blocks)
    # The outer tr(ABC) tensor tests C[q,p], the binary map tests Z[i,j].
    got = [blocks[(j//u)*N+i//u][(i % u)*u+j % u].value
           for i, j in product(range(n), repeat=2)]
    if got != target:
        raise ArithmeticError("wrong matrix product")

    # A four-term path uses three sets of maps, four product vectors and
    # one vector sum. Transporting moves three external gates per child.
    cost = (2*v-1)*v*v
    if moved:
        linear = 4*maps+12*RANK+3*N*N-16*PATHS
        bill = linear*v*v+7*((RANK-4*PATHS)*cost+PATHS*(3*cost+2*v**3))
    else:
        child = 7*cost+15*v*v
        bill = (maps-PATHS)*u*u+(RANK-4*PATHS)*child+PATHS*(3*child+14*v**3)
    actual = Scalar.products + Scalar.adds + Scalar.scales
    if Scalar.products != 7*RANK*v**3 or actual != bill:
        raise ArithmeticError((n, moved, "arithmetic charge", actual, bill))
    print(n, "transported" if moved else "child", PATHS, "paths,",
          PATHS*u*u, "test additions saved,", actual, "operations")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="local pinned LITA generator")
    args = parser.parse_args()
    generator = base.generator(args.source)
    check(generator, 2, True)
    check(generator, 2, False)
    check(generator, 3, False)
    check(generator, 4, True)
