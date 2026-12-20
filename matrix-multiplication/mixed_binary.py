"""An adaptive depth-three binary product with a shared mixed addition.

See mixed-binary.md. All row signs, including those of the test map, are
taken from transported.factor via binary_orientation.directions.
"""
from array import array
from itertools import combinations, product

from binary_orientation import RAW, directions, line, local, menu
from weighted_lita import Tape


# Flip row, inner and column index respectively (bits 0, 1, 2).
# Keys are the zero-based term indices on the first two axes.
FLIPS = {(0, 4): 1, (6, 3): 1, (5, 4): 6, (6, 4): 2}
WORDS = tuple(product(RAW, repeat=3))
ROUNDS = ((63, 44, 50, 45, 31, 34, 22, 22, 14),
          (64, 46, 56, 55, 35, 33, 21, 12, 5),
          (64, 46, 56, 55, 37, 36, 19, 9, 5))


def signed_targets(slot):
    rows = directions(slot, 0)
    for i, j in product(range(7), repeat=2):
        for child in directions(slot, FLIPS.get((i, j), 0)):
            yield rows[i], rows[j], child


def helpers(slot):
    rows = menu(slot, 0)
    raw = [v for v in rows if v in RAW]
    miss, = set(RAW) - set(raw)
    s = rows[4]
    for z in RAW:
        yield (rows[6] if slot == 0 and z == miss else s), miss, z
    for v in raw:
        yield s, v, miss
        if slot != 0 or v != RAW[0]:
            yield v, s, miss
    if slot != 0:
        yield s, s, miss


def recipes(pool):
    """For each direction w list all signed identities w = ±u ±v."""
    out = {v: [] for v in pool}
    for u, v in combinations(sorted(pool), 2):
        for sign in (1, -1):
            z = tuple(x + sign*y for x, y in zip(u, v))
            w = line(z)
            if w in out:
                t = 1 if z == w else -1
                out[w].append((t, u, t*sign, v))
    return out


def mixed_pair(wires, tape):
    """Insert Z and its two consumers when all four inputs are present."""
    a, _, c, d = RAW
    s, u = menu(0, 0)[4:6]  # normalized c+d, a-c-d
    source = (s, s, d), (u, s, c), (a, s, c), (a, s, d)
    if not all(word in wires for word in source):
        return False
    if (s, s, s) in wires or (u, s, s) in wires:
        raise ArithmeticError("mixed output already present")
    x, y, z, w = (wires[word] for word in source)
    shared = tape.add(x, -y)
    wires[s, s, s] = tape.add(shared, z)
    wires[u, s, s] = tape.add(w, -shared)
    return True


def encoder(slot):
    """Return the signed 64-to-343 forward tape, including all helpers."""
    signed = list(signed_targets(slot))
    targets = [tuple(map(line, word)) for word in signed]
    extra = list(helpers(slot))
    wires = {w: j for j, w in enumerate(WORDS, 1)}
    needed = set(targets + extra)
    if (len(set(targets)) != 343 or len(needed & wires.keys()) != 27
            or len(needed) != 343 + (9 if slot == 0 else 11)):
        raise ArithmeticError("unexpected target or helper count")
    pool = set(RAW).union(*needed)
    lines = recipes(pool)
    tape = Tape(64)
    mixed = False
    rounds = []
    while needed - wires.keys():
        before = len(wires)
        previous = wires.copy()
        for word in sorted(needed - wires.keys()):
            for k, w in enumerate(word):
                for p, x, q, y in lines[w]:
                    a = word[:k] + (x,) + word[k+1:]
                    b = word[:k] + (y,) + word[k+1:]
                    if a in previous and b in previous:
                        wires[word] = tape.add(p*wires[a], q*wires[b])
                        break
                if word in wires:
                    break
        if slot == 0 and len(rounds) == 3:
            if not mixed_pair(previous, tape):
                raise ArithmeticError("unavailable inputs to mixed gate")
            wires.update(previous)
            mixed = True
        rounds.append(len(wires) - before)
        if len(wires) == before:
            raise ArithmeticError("unreachable directions", needed - wires.keys())
    if tuple(rounds) != ROUNDS[slot]:
        raise ArithmeticError("wrong synchronous closure", rounds)
    tape.outputs = []
    for word, original in zip(targets, signed, strict=True):
        sign = (-1)**sum(v != u for v, u in zip(word, original))
        tape.outputs.append(sign*wires[word])
    if len(tape.gates) != (326, 327, 327)[slot] or tape.scales or mixed != (slot == 0):
        raise ArithmeticError("unexpected gate count")
    return tape


def verify(slot, tape):
    """Verify each signed coefficient, liveness, and the transpose charge."""
    rows = list(signed_targets(slot))
    for j, (a, b, c) in enumerate(product(range(4), repeat=3)):
        actual = tape.apply([int(i == j) for i in range(64)])
        if actual != [x[a]*y[b]*z[c] for x, y, z in rows]:
            raise ArithmeticError("wrong signed column", slot, j)
    live = set(map(abs, tape.outputs))
    for j in range(len(tape.gates)-1, -1, -1):
        x, y, _ = tape.gates[j]
        if tape.n + 1 + j not in live:
            raise ArithmeticError("dead gate", slot, j)
        live.update((abs(x), abs(y)))
    if len(live) != tape.n + len(tape.gates):
        raise ArithmeticError("unused input", slot)
    return 2*len(tape.gates) + len(tape.outputs) - len(live)


def address(i, j):
    """Three interleaved binary row/column pairs, most significant first."""
    return sum((2*((i >> k) & 1) + ((j >> k) & 1))*4**k for k in range(3))


def contraction(tapes):
    """Contract the actual sparse signed rows and check all 64^3 entries."""
    def support(tape):
        columns = [tape.apply([int(i == j) for i in range(64)]) for j in range(64)]
        return [[(i, z) for i, z in enumerate(row) if z] for row in zip(*columns)]

    coeff = array("i", [0])*(64**3)
    for left, right, test in zip(*(support(tape) for tape in tapes), strict=True):
        for (x, a), (y, b), (z, c) in product(left, right, test):
            coeff[(x*64+y)*64+z] += a*b*c
    for i, h, j in product(range(8), repeat=3):
        coeff[(address(i, h)*64+address(h, j))*64+address(i, j)] -= 1
    if any(coeff):
        raise ArithmeticError("incorrect order-eight tensor")


def dense(tapes):
    a, b = [0]*64, [0]*64
    for i, j in product(range(8), repeat=2):
        a[address(i, j)] = (5*i + 2*j + i*j) % 13 - 6
        b[address(i, j)] = (i*i + 3*j + i*j) % 17 - 8
    terms = [x*y for x, y in zip(tapes[0].apply(a), tapes[1].apply(b), strict=True)]
    c = tapes[2].transpose(terms)
    for i, j in product(range(8), repeat=2):
        if c[address(i, j)] != sum(a[address(i, k)]*b[address(k, j)] for k in range(8)):
            raise ArithmeticError("wrong dense product", i, j)


if __name__ == "__main__":
    local()  # All 64 coefficients under each of the eight coupled flips.
    tapes = [encoder(s) for s in range(3)]
    reverse = [verify(s, tape) for s, tape in enumerate(tapes)]
    contraction(tapes)
    dense(tapes)
    print("Exact binary tensor identities and signed tapes verified")
    print("Forward", [len(t.gates) for t in tapes], "test transpose", reverse[2])
