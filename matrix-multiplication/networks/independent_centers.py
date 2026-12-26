"""Fixed centers for the split-label construction in independent.py.

Search the supports of eight independent products with six labels, two
omissions per slot, label 5 split into two t-point banks and two pivots.
Each of the five ordinary labels uses either a full weighted section or
a fixed center (always active) and its two partner sections. The result
is optimal among these supports with at least three fixed centers. It
does not lower-bound less structured filters or other multiplication.

Run python3 -B -S independent_centers.py. No files are generated.
"""
from collections import Counter
from itertools import combinations, combinations_with_replacement, product
from math import comb, prod
from random import Random

from independent import (LABELS, ROWS8, SLOTS, active, along, axes, evaluate,
                         mixed, omitted, roles, shifted, split, weighted)


CENTERS = (0, 1, 2, None, None)
ROWS = ((40, 5, 18), (6, 48, 9), (34, 12, 17), (36, 17, 10),
        (20, 33, 10), (10, 36, 17), (6, 24, 33), (24, 5, 34))
BANK, PIVOT = 178, 218
BEST = (12, 116, 282, 274, 124, 26, 2)


def bank_choices(centers):
    """Choose rows with distinct (slot omitting 5, its second omission).

    If two rows shared such a pair, substituting one for the other in
    that slot of a diagonal triple would keep the split-label pairing.
    All ordinary pairings have full rank, even with partners exchanged.
    Thus that mixed term could not vanish.
    """
    edges = [[(1 << i) | (1 << j) for i, j in combinations(range(5), 2)
              if s not in (centers[i], centers[j])] for s in SLOTS]
    options = {}
    for s, h in product(SLOTS, range(5)):
        if centers[h] == s:
            continue
        a, b = [u for u in SLOTS if u != s]
        for x, y in product(edges[a], edges[b]):
            if x | y | (1 << h) == 31:
                row = [0]*3
                row[s], row[a], row[b] = 32 | (1 << h), x, y
                options.setdefault((s, h), []).append(tuple(row))

    for roots in combinations(sorted(options, key=lambda k: len(options[k])), 8):
        masks = [{32 | (1 << h) for s, h in roots if s == u} for u in SLOTS]

        def conflict(row, other):
            # A mixed partition uses a split-label omission and two active
            # occurrences from different rows. The latter need distinct banks.
            return any((63 ^ (row[a] | other[b])) in masks[3-a-b]
                       for a in SLOTS for b in SLOTS if a != b)

        def extend(rows, bank):
            r = len(rows)
            if r == 8:
                yield rows, bank
                return
            for row in options[roots[r]]:
                for bit in range(2 if r else 1):  # normalize a global bank swap
                    if not any(bank >> i & 1 == bit and conflict(row, other)
                               for i, other in enumerate(rows)):
                        yield from extend(rows+(row,), bank | (bit << r))

        yield from extend((), 0)


def pivots(rows):
    """Opposite pivots on diagonals and mixed pairs. Normalize one swap."""
    misses = omitted(rows, 5)
    upper = roles(rows, 5, 0, True)
    constraints = []
    for triple in mixed(rows):
        (s, r), (h, u) = [(s, r) for s, r in enumerate(triple)
                          if not misses[s] >> r & 1]
        rhs = 1 ^ (upper[s] >> r & 1) ^ (upper[h] >> u & 1)
        constraints.append((r, u, rhs))
    for mask in range(0, 256, 2):
        if all(((mask >> r) ^ (mask >> u)) & 1 == rhs for r, u, rhs in constraints):
            yield mask


def profile(rows, bit):
    """Count fibers by how many ordinary labels take a generic value."""
    out = [0]*6
    for flag in (0, 1):
        live = []
        for s in SLOTS:
            exceptions = {0}
            for i, row in enumerate(rows):
                if row[s] & 32 or bit[s] >> i & 1 == flag:
                    v = row[s] & 31
                    while v:
                        exceptions.add(v)
                        v = (v-1) & row[s]
            live.append(exceptions)
        for x in live[0]:
            for y in live[1]:
                if x & y:
                    continue
                for z in live[2]:
                    if not (x | y) & z:
                        out[5-(x | y | z).bit_count()] += 1
    return tuple(out)


def coefficients(rows, bank, pivot):
    p = profile(rows, (bank,)*3)
    q = profile(rows, roles(rows, 5, pivot, True))
    return tuple(x+y+z for x, y, z in zip(p+(0,), (0,)+p, q+(0,)))


def certify_search():
    totals = Counter()
    seen = False
    target = shifted(BEST)
    for n in (5, 4, 3):
        # Permute slot names and ordinary labels to sort center frequencies.
        for fixed in combinations_with_replacement(SLOTS, n):
            if not fixed.count(0) >= fixed.count(1) >= fixed.count(2):
                continue
            centers = fixed+(None,)*(5-n)
            for rows, bank in bank_choices(centers):
                totals[n, "banks"] += 1
                for pivot in pivots(rows):
                    totals[n, "pivots"] += 1
                    price = coefficients(rows, bank, pivot)
                    assert all(a <= b for a, b in zip(target, shifted(price)))
                    if (centers, rows, bank, pivot) == (CENTERS, ROWS, BANK, PIVOT):
                        assert price == BEST
                        seen = True
        print(n, "centers", totals[n, "banks"], "bank choices,",
              totals[n, "pivots"], "bank and pivot choices")
    assert seen and totals == {(3, "banks"): 1322, (3, "pivots"): 4022}


def lower_bound():
    """Any two nonempty banks, even with no fixed centers.

    Within one slot and bank, active pair masks must be distinct. Otherwise
    substituting the duplicate into a diagonal leaves a nonzero pairing
    on its common bank and nonsingular pairings on every ordinary label.
    The singleton roots are distinct across both banks by the same argument.
    A single bank cannot filter any mixed partition, and at least two such
    partitions exist by the six-label bound in ../omission-minimum.md.
    """
    def vertices(edges):
        return next(v for v in range(6) if comb(v, 2) >= edges)

    for roots in product(range(6), repeat=3):
        if sum(roots) != 8:
            continue
        for a in product(*(range(n+1) for n in roots)):
            if sum(a) in (0, 8):
                continue
            b = tuple(n-x for n, x in zip(roots, a))
            singles = doubles = 0
            for bank in (a, b):
                # At one digit of this bank, all rows omitting the split
                # label and all active occurrences in this bank survive.
                v = [max(n, vertices(sum(bank)-k)) for n, k in zip(roots, bank)]
                singles += sum(v)
                # Two exceptions in one slot, or disjoint singletons in two.
                doubles += 2*sum(bank)+sum(x*y-min(x, y) for x, y in combinations(v, 2))
            assert singles >= 18 and doubles >= 52

    # Ignore both pivots and every pattern with >=3 exceptions. The
    # remaining lower bound is t*(2z^5+18z^4+52z^3), z=t-1. Subtract G6.
    grid = weighted.coefficients(weighted.ROWS[6])
    delta = [a-b for a, b in zip((0, 0, 0, 52, 70, 20, 2), grid)]
    assert evaluate(delta, 16) > 2*7**8
    # Certify D(2t) > 49 D(t) for t >= 16 by expanding in t-16.
    for k in range(7):
        assert sum(c*comb(i, k)*(2**k*31**(i-k)-49*15**(i-k))
                   for i, c in enumerate(delta) if i >= k) > 0
    print("Split lower bound exceeds grid6 + two Strassen for powers of two t >= 16")


def center_maps(j, center, t):
    """Center P=e_i-e_r, partner E=e_i, partner-dependent exclusion r."""
    exclusions = {s: i for i, s in enumerate(h for h in SLOTS if h != center)}
    table = {}
    for r in ROWS8:
        partner, = [s for s in active(ROWS, r, j) if s != center]
        skip = exclusions[partner]
        digits = [i for i in range(t+1) if i != skip]
        for slot in (center, partner):
            table[r, slot] = [[int(y == i)-int(slot == center and y == skip)
                               for i in digits] for y in range(t+1)]
    return [1]*(t+1), 1, table


def check(t):
    """Factorized coefficient check and literal dense trilinear evaluation."""
    w, scale, bank = weighted.kernels(t, unit=t % 2 == 0)
    labels = []
    for j, c in enumerate(CENTERS):
        if c is None:
            labels.append((w, scale, {(r, s): bank[(*active(ROWS, r, j), s)]
                                     for r in ROWS8 for s in active(ROWS, r, j)}))
        else:
            labels.append(center_maps(j, c, t))
    labels.append(split(t, BANK, PIVOT, ROWS, 5))
    assert len(mixed(ROWS)) == 8
    for ids in product(ROWS8, repeat=3):
        diagonal = len(set(ids)) == 1
        for weights, factor, table in labels:
            mats = [table[r, s] for s, r in enumerate(ids) if (r, s) in table]
            if len(mats) <= 1:
                # On a center label only the centered slot can be alone.
                assert not diagonal
                if mats:
                    assert all(sum(a*b for a, b in zip(weights, col)) == 0
                               for col in zip(*mats[0]))
                else:
                    assert sum(weights) == 0
                break
            if len(mats) == 2:
                g = [sum(v*x[i]*y[k] for v, x, y in zip(weights, *mats))
                     for i, k in product(range(t), repeat=2)]
                if diagonal:
                    assert g == [factor*int(i == k) for i, k in product(range(t), repeat=2)]
                elif not any(g):
                    break
        else:
            assert diagonal

    rng, n = Random(885+t), t*t
    inputs = [[[rng.randrange(-7, 8) for _ in range(n*n)] for r in ROWS8] for s in SLOTS]
    expected = sum(a[i*n+h]*b[h*n+k]*z[i*n+k] for a, b, z in zip(*inputs)
                   for i, h, k in product(range(n), repeat=3))
    weights = [w for w, _, _ in labels]
    encoded = [[] for s in SLOTS]
    for s, r in product(SLOTS, ROWS8):
        values, sizes = inputs[s][r], [t]*4
        order = axes(ROWS, r, s)
        for axis, j in enumerate(order):
            values = along(values, axis, labels[j][2][r, s], sizes)
        encoded[s].append((order, values))
    live = [[[sum(1 << r for r in ROWS8 if (r, s) not in table or any(table[r, s][y]))
              for s in SLOTS] for y in range(len(w))] for w, _, table in labels]
    total = count = 0
    for point in product(*(range(len(w)) for w in weights)):
        masks = [255]*3
        for j, y in enumerate(point):
            for s, m in enumerate(live[j][y]):
                masks[s] &= m
        if not all(masks):
            continue
        count += 1
        term = prod(w[y] for w, y in zip(weights, point))
        for s in SLOTS:
            v = 0
            for r, (order, entries) in enumerate(encoded[s]):
                if masks[s] >> r & 1:
                    i = 0
                    for j in order:
                        i = i*len(weights[j])+point[j]
                    v += entries[i]
            term *= v
        total += term
    assert total == expected*prod(f for _, f, _ in labels)
    assert count == evaluate(BEST, t)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires assertions enabled")
    certify_search()
    lower_bound()
    for t in (2, 3):
        check(t)
    print("Checked 512 triples and a dense integer contraction at each t=2,3")
    print("coefficients in t-1", BEST)
    print("t q split grid6+classical2 grid6+strassen2 strassen8")
    for t in (2, 4, 8, 16, 32, 64):
        baseline = weighted.rank_bound(6, t)
        strassen = 7**(2*(t.bit_length()-1))
        print(t, t*t, evaluate(BEST, t), baseline+2*t**6, baseline+2*strassen, 8*strassen)
