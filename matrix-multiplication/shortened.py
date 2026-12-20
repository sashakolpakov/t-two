"""Shorten the centered 23- and 24-product schedules over the rationals.

Each tuple in EXTRA selects the zero-padded embedding E on one active
axis. All choices are checked by enumeration of the mixed products.
"""
from functools import cache
from itertools import product

from centered import SUPPORTS, bits, certificate as full_certificate


# Zero-based (row, slot, coordinate). Row numbering is local to each support.
EXTRA = {
    23: {(1,2,5), (3,0,0), (4,0,2), (5,2,2), (8,0,4), (10,2,1),
         (11,0,4), (12,2,5), (15,0,3), (17,2,1), (19,2,2), (20,0,3), (22,0,0)},
    24: {(1,2,5), (3,0,0), (5,2,2), (8,0,4), (10,1,3), (11,2,1), (12,0,4),
         (13,2,5), (14,1,5), (16,0,3), (18,2,1), (20,2,2), (21,0,3), (23,0,0)},
}
# Descending powers of t, the dimension before padding.
COEFFICIENTS = {
    23: (1, 15, 90, 270, 475, 531, 390, 184, 50, 6),
    24: (1, 15, 92, 276, 488, 556, 420, 204, 57, 7),
}
ALL = 511


def rank_bound(p, t):
    if t < 1:
        raise ValueError("expected a positive integer")
    value = 0
    for coefficient in COEFFICIENTS[p]:
        value = value*t + coefficient
    return value


def embeddings(p):
    """O is the omitted slot. P pairs with either Q or E."""
    maps = []
    used = set()
    for i, row in enumerate(SUPPORTS[p]):
        codes = [["O"]*9 for _ in range(3)]
        for x in range(9):
            first, last = [s for s in range(3) if not row[s] >> x & 1]
            if x >= 6:
                earlier = (0,2,1)[x-6]  # always active at labels 6,7,8
                if earlier not in (first, last):
                    raise ArithmeticError("missing common active slot")
                later = first + last - earlier
                codes[earlier][x], codes[later][x] = "P", "E"
            elif (i, first, x) in EXTRA[p] or (i, last, x) in EXTRA[p]:
                later = first if (i, first, x) in EXTRA[p] else last
                used.add((i, later, x))
                codes[first+last-later][x], codes[later][x] = "P", "E"
            else:
                codes[first][x], codes[last][x] = "P", "Q"
        maps.append(tuple("".join(code) for code in codes))
    if used != EXTRA[p]:
        raise ArithmeticError("invalid or conflicting E assignment")
    return tuple(maps)


def participants(rows, d):
    """For a pair deletion keep the projections of actual surviving triples."""
    columns = tuple(zip(*rows))
    full = tuple(tuple(i for i, mask in enumerate(col) if mask & d == d)
                 for col in columns)
    if d.bit_count() < 2:
        return full
    surviving = []
    for triple in product(*full):
        a, b, c = (col[i] for col, i in zip(columns, triple))
        if a & b == b & c == a & c == d:
            surviving.append(triple)
    if not surviving:
        raise ArithmeticError("empty pair correction")
    return tuple(tuple(sorted(set(ids))) for ids in zip(*surviving))


def check_mixed(rows, maps, membership):
    """Check the actual coefficient of every triple, after pruning."""
    killed = canceled = 0
    for triple in product(range(len(rows)), repeat=3):
        a, b, c = (rows[i][s] for s, i in enumerate(triple))
        twice = ((a & b) | (a & c) | (b & c)) ^ (a & b & c)
        if any(maps[i][s][x] in "PQ"
               for x in bits(twice) for s, i in enumerate(triple)):
            killed += 1
            continue
        coefficient = sum((-1)**d.bit_count() for d, slots in membership.items()
                          if all(i in slots[s] for s, i in enumerate(triple)))
        if coefficient != int(triple[0] == triple[1] == triple[2]):
            raise ArithmeticError(f"wrong coefficient {coefficient} for {triple}")
        canceled += coefficient == 0
    if killed + canceled + len(rows) != len(rows)**3:
        raise ArithmeticError("incorrect census")
    return killed, canceled


def short_axes(maps, d, slots):
    """If one slot is constant and one centered, difference the third."""
    result = {}
    for x in bits(ALL ^ d):
        labels = [{maps[i][s][x] for i in ids} for s, ids in enumerate(slots)]
        constant = next((s for s in range(3) if labels[s] == {"O"}), None)
        zero_sum = next((s for s in range(3) if labels[s] <= {"P","Q"}), None)
        if constant is not None and zero_sum is not None:
            result[x] = 3 - constant - zero_sum
    return result


def live_masks(maps, d, slots, axes):
    """Enumerate exactly the positions potentially nonzero after zero padding."""
    grid = ALL ^ d ^ sum(1 << x for x in axes)
    zeros = [[sum(1 << x for x in bits(grid) if maps[i][s][x] == "E") for i in ids]
             for s, ids in enumerate(slots)]
    live = []
    mask = grid
    while True:
        if all(any(not z & mask for z in lane) for lane in zeros):
            live.append(mask)
        if not mask:
            return tuple(live)
        mask = (mask-1) & grid


@cache
def plan(p):
    rows = SUPPORTS[p]
    maps = embeddings(p)
    slots = {d: participants(rows, d) for d in full_certificate(p)}
    census = check_mixed(rows, maps, slots)
    jobs = {}
    counts = [0]*10
    for d, participants_d in slots.items():
        axes = short_axes(maps, d, participants_d)
        live = live_masks(maps, d, participants_d, axes)
        for mask in live:
            counts[d.bit_count()+mask.bit_count()] += 1
        jobs[d] = participants_d, axes, live
    if tuple(counts) != COEFFICIENTS[p]:
        raise ArithmeticError(f"changed rank polynomial {counts}")
    return maps, jobs, census

def small_batch(x, y):
    """Execute the shortened schedules exactly at t=2 or t=3 on integer inputs."""
    import numpy as np

    p = len(x)
    t = 2 if x.shape == (p,8,8) else 3
    m = t+1
    q = t**3
    if x.shape != (p,q,q) or y.shape != x.shape:
        raise ValueError("expected matching 8x8 or 27x27 integer inputs")
    rows = SUPPORTS[p]
    maps, jobs, _ = plan(p)
    eye = np.eye(t, dtype=object)
    primal = np.vstack([eye, -np.ones((1,t), dtype=object)])
    pad = np.vstack([eye, np.zeros((1,t), dtype=object)])
    # Integer representatives. Each diagonal coordinate is scaled by m.
    matrices = {"P": primal, "E": m*pad, "Q": primal @ (m*eye - 1)}
    for name in ("Q","E"):
        if not np.array_equal(primal.T @ matrices[name], m*eye):
            raise ArithmeticError("wrong pairing")
    for name in ("P","Q"):
        if np.any(matrices[name].sum(axis=0)):
            raise ArithmeticError("wrong centering")

    def along(a, j, mat):
        return np.moveaxis(np.tensordot(mat, a, axes=(1,j)), 0, j)

    def encode(a, i, s):
        u, v, w = rows[i]
        labels = bits(v)+bits(w) if s == 0 else bits(w)+bits(u)
        a = a.astype(object).reshape((t,)*6)
        for j, label in enumerate(labels):
            a = along(a, j, matrices[maps[i][s][label]])
        return a.transpose(np.argsort(labels)).reshape(
            tuple(m if j in labels else 1 for j in range(9)))

    inputs = [[encode(a, i, s) for i, a in enumerate(arrays)]
              for s, arrays in enumerate((x,y))]
    result = np.zeros((p,)+(m,)*6, dtype=object)
    charged = 0
    for d, (slots, axes, live) in jobs.items():
        shape = tuple(1 if d >> j & 1 else m for j in range(9))

        def aggregate(s):
            a = np.zeros(shape, dtype=object)
            for i in slots[s]:
                a += inputs[s][i]
            for j, target in axes.items():
                a = along(a, j, primal.T if target == s else pad.T)
            return a

        left, right = aggregate(0), aggregate(1)
        z = np.zeros_like(left)
        for last in live:
            select = tuple(t if last >> j & 1 else slice(0,t) for j in range(9))
            z[select] = left[select]*right[select]
            charged += np.size(z[select])
        for j, target in axes.items():
            z = along(z, j, primal if target == 2 else pad)
        for i in slots[2]:
            marginal = z.sum(axis=tuple(bits(rows[i][2])))
            result[i] += (-m)**d.bit_count()*marginal
    if charged != rank_bound(p,t):
        raise ArithmeticError("wrong product count")
    outputs = np.empty((p,q,q), dtype=object)
    for i, (u,v,w) in enumerate(rows):
        labels = bits(v)+bits(u)
        a = result[i]
        for j, label in enumerate(sorted(labels)):
            a = along(a, j, matrices[maps[i][2][label]].T)
        a = a.transpose([sorted(labels).index(l) for l in labels]).reshape(q,q)
        if np.any(a % m**9):
            raise ArithmeticError("nonintegral result for integer inputs")
        outputs[i] = a // m**9
    return outputs


def fixture(p, t=2):
    import numpy as np

    rng = np.random.default_rng(6231+p)
    q = t**3
    x, y = rng.integers(-3, 4, (2,p,q,q))
    out = small_batch(x,y)
    if not np.array_equal(out, x@y):
        raise ArithmeticError("shortened multiplication failed")
    print(f"{p} dense order-{q} products, {p*q*q} entries exact, {rank_bound(p,t)} gates")


if __name__ == "__main__":
    for batch in sorted(COEFFICIENTS):
        _, _, counts = plan(batch)
        print(f"p={batch}, killed {counts[0]}, canceled {counts[1]}, "
              f"diagonal {batch}, t=16 bound {rank_bound(batch,16)}")
        fixture(batch)
        fixture(batch,3)
