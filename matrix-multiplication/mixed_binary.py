"""An adaptive depth-three binary product with a shared addition in each input.

See mixed-binary.md. All row signs, including those of the test map, are
taken from transported.factor via binary_orientation.directions.
"""
from array import array
from itertools import combinations, product

from binary_orientation import RAW, directions, line, local, menu
from weighted_lita import Tape


# Flip row, inner and column index respectively (bits 0, 1, 2).
# Keys are the zero-based term indices on the first two axes.
FLIPS = {(0, 4): 3, (2, 4): 2, (5, 4): 6, (6, 0): 2,
         (6, 3): 1, (6, 4): 6, (6, 5): 4}
WORDS = tuple(product(RAW, repeat=3))
ROUNDS = ((63, 44, 50, 45, 30, 32, 21, 25, 13, 2),
          (63, 44, 51, 43, 29, 34, 20, 22, 17, 2),
          (64, 46, 56, 56, 37, 34, 19, 10, 5))


def signed_targets(slot):
    rows = directions(slot, 0)
    for i, j in product(range(7), repeat=2):
        for child in directions(slot, FLIPS.get((i, j), 0)):
            yield rows[i], rows[j], child


def helpers(slot):
    rows = menu(slot, 0)
    raw = [v for v in rows if v in RAW]
    miss, = set(RAW) - set(raw)
    if slot == 1:
        # Transpose the first two axes and choose right term 6 as pivot.
        pivot = rows[6]
        for z in RAW:
            yield miss, (rows[4] if z == miss else pivot), z
        for v in raw:
            yield v, pivot, miss
            if v != RAW[0]:
                yield pivot, v, miss
        return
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


def mixed_pair(wires, tape, slot):
    """Use s+u=a, p±q=v. Share one rank-two sum across two target lines."""
    a = RAW[0]
    if slot == 0:
        s, u = menu(0, 0)[4:6]
        p, q, v = RAW[3], RAW[2], s
        sign = 1
        def word(i, k):
            return i, s, k
    else:
        s, u = menu(1, 0)[6], menu(1, 0)[5]
        p, q, v = RAW[0], RAW[1], menu(1, 0)[4]
        sign = -1
        def word(i, k):
            return s, i, k
    source = word(s, p), word(u, q), word(a, q), word(a, p)
    if not all(item in wires for item in source):
        return False
    if word(s, v) in wires or word(u, v) in wires:
        raise ArithmeticError("mixed output already present")
    x, y, z, w = (wires[item] for item in source)
    shared = tape.add(x, -sign*y)
    wires[word(s, v)] = tape.add(shared, sign*z)
    wires[word(u, v)] = tape.add(w, -shared)
    return True


def encoder(slot):
    """Return the signed 64-to-343 forward tape, including all helpers."""
    signed = list(signed_targets(slot))
    targets = [tuple(map(line, word)) for word in signed]
    extra = list(helpers(slot))
    wires = {w: j for j, w in enumerate(WORDS, 1)}
    needed = set(targets + extra)
    if (len(set(targets)) != 343 or len(needed & wires.keys()) != 27
            or len(needed) != 343 + (9 if slot < 2 else 11)):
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
        if slot < 2 and not mixed and mixed_pair(previous, tape, slot):
            wires.update(previous)
            mixed = True
            if len(rounds) != 3:
                raise ArithmeticError('mixed gate round')
        rounds.append(len(wires) - before)
        if len(wires) == before:
            raise ArithmeticError("unreachable directions", needed - wires.keys())
    if tuple(rounds) != ROUNDS[slot]:
        raise ArithmeticError('wrong synchronous closure', rounds)
    tape.outputs = []
    for word, original in zip(targets, signed, strict=True):
        sign = (-1)**sum(v != u for v, u in zip(word, original))
        tape.outputs.append(sign*wires[word])
    if len(tape.gates) != (326, 326, 327)[slot] or tape.scales or mixed != (slot < 2):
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
