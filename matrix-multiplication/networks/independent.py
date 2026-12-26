"""Eight independent products on six labels. Run with python3 -B -S independent.py.

Each of the eight rows owns three independent matrices. No block reuse or
sign cancellation is assumed. Prices count only bilinear products. The
finite search optimizes two named supports with one split label, one bank
per row and opposite pivots, not arbitrary linear maps or multiplication.

For a weighted label of length n, centered columns live in a space with
radical the constants. On the quotient of dimension n-2 each of the two
maps has rank t by diagonal duality. Making a whole mixed pairing zero
requires orthogonal t-dimensional spaces, hence n >= 2t+2. Each unwanted
partition of independent rows needs at least one such pairing, since its
coefficient tensor is a permuted tensor product of the six pairings.
"""
from collections import Counter
from itertools import product
from math import comb, prod
from pathlib import Path
from random import Random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import beyond_six
import weighted_sections as weighted
from paired_six import along

ROWS = {"cycle": beyond_six.GRIDS["6-cycle"][1], "paired": weighted.ROWS[8]}
SLOTS, LABELS, ROWS8 = range(3), range(6), range(8)
FULL = 255


def evaluate(coeff, t):
    return sum(c*(t-1)**i for i, c in enumerate(coeff))


def mixed(rows):
    return [ids for ids in product(ROWS8, repeat=3) if len(set(ids)) > 1
            and rows[ids[0]][0] | rows[ids[1]][1] | rows[ids[2]][2] == 63]


def active(rows, r, j):
    return tuple(s for s in SLOTS if not rows[r][s] >> j & 1)


def axes(rows, r, s):
    return tuple(j for h in ((1, 2), (2, 0), (1, 0))[s]
                 for j in LABELS if rows[r][h] >> j & 1)


def roles(rows, j, mask, opposite):
    """Bit r of each slot mask chooses its bank, pivot or spoke type."""
    out = [0, 0, 0]
    for r in ROWS8:
        lo, hi = active(rows, r, j)
        bit = mask >> r & 1
        out[lo] |= bit << r
        out[hi] |= (bit ^ opposite) << r
    return tuple(out)


def omitted(rows, j):
    return tuple(sum(1 << r for r in ROWS8 if rows[r][s] >> j & 1) for s in SLOTS)


def fibers(rows, special):
    """Stream live row masks after fixing all nonspecial coordinates."""
    flags = [omitted(rows, j) for j in LABELS if j not in special]
    for word in product(range(4), repeat=len(flags)):
        live = [FULL]*3
        for s, column in zip(word, flags):
            if s != 3:
                live[s] &= column[s]
        if all(live):
            yield word.count(3), tuple(live)


def profiles(rows, j, opposite):
    """Enumerate all bank/pivot assignments up to common complementation."""
    misses = omitted(rows, j)
    pairs = [[(s, r) for s, r in enumerate(ids) if not misses[s] >> r & 1]
             for ids in mixed(rows)]
    live = list(fibers(rows, {j}))
    for mask in range(0, 256, 2):
        assignment = roles(rows, j, mask, opposite)
        if any(((assignment[s] >> r) ^ (assignment[h] >> u)) & 1 == 0
               for (s, r), (h, u) in pairs):
            continue
        counts = [0]*6
        for flip in (0, FULL):
            a, b, c = ((x ^ flip) | m for x, m in zip(assignment, misses))
            for k, (x, y, z) in live:
                counts[k] += int(bool(x & a and y & b and z & c))
        yield tuple(counts), mask


def shifted(coeff):
    """Expand in nonnegative powers of t-2 to certify all t >= 2."""
    return tuple(sum(comb(i, k)*c for i, c in enumerate(coeff) if i >= k)
                 for k in range(len(coeff)))


def optimize(rows):
    winners = []
    for opposite in (False, True):
        choices = [(p, j, mask) for j in LABELS for p, mask in profiles(rows, j, opposite)]
        best = min(choices, key=lambda item: item[0][::-1])
        for p, _, _ in choices:
            assert all(x <= y for x, y in zip(shifted(best[0]), shifted(p)))
        winners.append(best)
    (banks, j, bank_mask), (pivots, h, pivot_mask) = winners
    assert j == h
    # Each bank has t = (t-1)+1 digits. Each pivot occurs once.
    coeff = tuple(x+y+z for x, y, z in zip(banks+(0,), (0,)+banks, pivots+(0,)))
    return coeff, j, bank_mask, pivot_mask


def doubled(t, swap, rows, j):
    """Two copies of a star's harmonic edge differences.

    In terminal coordinates P_i=e_i-e_t and D_i=(t+1)e_i-1 are centered
    bases dual up to t+1. X=(P,P), Y=(D,-D) have zero self-pairings.
    """
    m = t+1
    w = [1]*m+[-1]*m
    p = [[int(a == i)-int(a == t) for i in range(t)] for a in range(m)]
    d = [[m*int(a == i)-1 for i in range(t)] for a in range(m)]
    maps = (p+p, d+[[-v for v in row] for row in d])
    which = roles(rows, j, swap, True)
    return w, 2*m, {(r, s): maps[which[s] >> r & 1]
                    for r in ROWS8 for s in active(rows, r, j)}


def split(t, bank_mask, pivot_mask, rows, j):
    """One signed two-point spoke per digit in each active map."""
    weights = [1]*t+[-1]*t+[1, -1]
    pivots = roles(rows, j, pivot_mask, True)
    maps = {}
    for r in ROWS8:
        start = t*(bank_mask >> r & 1)
        for k, s in enumerate(active(rows, r, j)):
            pivot = 2*t+(pivots[s] >> r & 1)
            matrix = [[0]*t for _ in weights]
            for i in range(t):
                a = start+i
                matrix[a][i] = weights[a] if k else 1
                matrix[pivot][i] = -matrix[a][i]*weights[a]*weights[pivot]
            maps[r, s] = matrix
    return weights, 1, maps


def verify(rows, special, t, expected_count):
    """Check every coefficient by factorization, then contract dense integers."""
    w, scale, maps = weighted.kernels(t, unit=t % 2 == 0)
    weights, scales, tables = [], [], []
    for j in LABELS:
        default = {(r, s): maps[(*active(rows, r, j), s)]
                   for r in ROWS8 for s in active(rows, r, j)}
        v, factor, table = special.get(j, (w, scale, default))
        assert sum(v) == 0
        for matrix in table.values():
            assert len(matrix) == len(v)
            assert all(sum(a*b for a, b in zip(v, col)) == 0 for col in zip(*matrix))
        weights.append(v)
        scales.append(factor)
        tables.append(table)
    for ids in product(ROWS8, repeat=3):
        diagonal = len(set(ids)) == 1
        for j, table in enumerate(tables):
            slots = [table[r, s] for s, r in enumerate(ids) if (r, s) in table]
            if len(slots) < 2:
                assert not diagonal
                break   # repeated omission, killed by a weighted mean or sum
            if len(slots) > 2:
                continue
            gram = [sum(v*x[i]*y[k] for v, x, y in zip(weights[j], *slots))
                    for i, k in product(range(t), repeat=2)]
            if diagonal:
                assert gram == [scales[j]*int(i == k) for i, k in product(range(t), repeat=2)]
            elif not any(gram):
                break
        else:
            assert diagonal

    def transform(r, s, values):
        order = axes(rows, r, s)
        sizes = [len(weights[j]) if s == 2 else t for j in order]
        for axis, j in enumerate(order):
            mat = tables[j][r, s]
            values = along(values, axis, tuple(zip(*mat)) if s == 2 else mat, sizes)
        return values

    rng, n = Random(701+t), t*t
    source = [[[rng.randrange(-5, 6) for _ in range(n*n)] for _ in ROWS8] for _ in (0, 1)]
    inputs = [[transform(r, s, source[s][r]) for r in ROWS8] for s in (0, 1)]
    outputs = [[0]*prod(len(weights[j]) for j in axes(rows, r, 2)) for r in ROWS8]
    live = [[sum(1 << r for r in ROWS8 if (r, s) not in table or any(table[r, s][a]))
             for s in SLOTS] for j, table in enumerate(tables) for a in range(len(weights[j]))]
    offsets = [sum(map(len, weights[:j])) for j in LABELS]
    orders = [[axes(rows, r, s) for r in ROWS8] for s in SLOTS]
    count = 0
    for point in product(*(range(len(v)) for v in weights)):
        masks = [FULL]*3
        for j, a in enumerate(point):
            for s, mask in enumerate(live[offsets[j]+a]):
                masks[s] &= mask
        if not all(masks):
            continue
        count += 1
        value = prod(weights[j][a] for j, a in enumerate(point))
        for s in SLOTS:
            total = 0
            for r in ROWS8:
                if not masks[s] >> r & 1:
                    continue
                i = 0
                for j in orders[s][r]:
                    i = i*len(weights[j])+point[j]
                if s == 2:
                    outputs[r][i] += value
                else:
                    total += inputs[s][r][i]
            if s != 2:
                value *= total
    assert count == expected_count
    for r in ROWS8:
        a, b = source[0][r], source[1][r]
        assert transform(r, 2, outputs[r]) == [
            prod(scales)*sum(a[i*n+h]*b[h*n+k] for h in range(n))
            for i, k in product(range(n), repeat=2)]


def wide_controls():
    """Same square target per row, rectangular classical point products."""
    for name in ("7-center", "7-cover", "8-center", "8-cover", "9-center"):
        shape = beyond_six.validate(name)
        counts = Counter(sum(shape)-mask.bit_count() for mask, _ in beyond_six.patterns(name))
        beyond_six.patterns.cache_clear()
        yield name, shape, tuple(counts[k] for k in range(sum(shape)+1))


def wide_price(t, shape, coeff):
    # d >= t already covers all three axes. Larger d can only increase cost.
    return min((evaluate(coeff, d)*prod((t*t+d**h-1)//d**h for h in shape), d)
               for d in range(2, t+1))


def main():
    if not __debug__:
        raise RuntimeError("Verification requires assertions enabled")
    results = {}
    for name, rows in ROWS.items():
        coeff, j, bank, pivot = optimize(rows)
        print(name, "mixed", len(mixed(rows)), "label", j, "bank", bank,
              "pivot", pivot, "coefficients", coeff)
        results[name] = coeff
        for t in (2, 3):
            verify(rows, {j: split(t, bank, pivot, rows, j)}, t, evaluate(coeff, t))
    assert results["paired"] == (14, 136, 322, 301, 132, 27, 2)
    cycle = ROWS["cycle"]
    for label_swaps in ({0: 0, 4: 0}, {0: 20}):
        counts = Counter(k for k, _ in fibers(cycle, label_swaps))
        coeff = tuple(counts[k] for k in range(7-len(label_swaps)))
        for t in (2, 3):
            special = {j: doubled(t, swap, cycle, j) for j, swap in label_swaps.items()}
            verify(cycle, special, t, evaluate(coeff, t)*(2*t+2)**len(special))
        results[len(label_swaps)] = coeff
    print("All 512 row triples and all eight dense outputs checked at t=2,3 per schedule.")
    controls = list(wide_controls())
    print("t q doubled2 doubled1 cycle paired classical8 strassen8 grid6+classical2 wide8(name,d)")
    for t in (2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 64, 128):
        q = t*t
        wide = min((wide_price(t, shape, coeff), name) for name, shape, coeff in controls)
        print(t, q, *(evaluate(results[k], t)*(2*t+2)**k for k in (2, 1)),
              *(evaluate(results[name], t) for name in ("cycle", "paired")),
              8*t**6, 8*7**(q.bit_length()-1) if q & (q-1) == 0 else "-",
              weighted.rank_bound(6, t)+2*t**6, wide[0][0], wide[1], wide[0][1])


if __name__ == "__main__":
    main()
