"""Classify supports of at least twelve rows with a two-label cover in every slot.

Each of nine labels has an assigned always-active center. Omission triples
in any one slot are distinct by the mixed-product condition. Four centers in
one slot would leave at most C(5,3) = 10 triples, so the three center groups
have size three and no label can be always active in a second slot.

In center group j let X_j be the part omitted by slot j-1 modulo three.
Slot s omits X_(s+1) and the complement of X_(s+2) in its group. These
sets total three labels exactly when all |X_j| are equal. A mixed triple
partitions the labels iff the choices agree on every shared group, so
different sizes cannot mix. At sizes 1 and 2 use the singleton or the
complementary singleton as the symbol. Each slot now supplies one edge
of a triangle. Every edge must occur once and every triangle must be a row.
"""
from collections import Counter
from itertools import combinations, permutations, product

from projected_grid import TWELVE


SYMBOLS = tuple(product(range(3), repeat=3))
PAIRS = tuple((1 << i) | (1 << j) for i, j in combinations(range(9), 2))


def valid(layer):
    edges = [{(r[j-1], r[j]) for r in layer} for j in range(3)]
    if any(len(e) != len(layer) for e in edges):
        return False
    return sum(all((r[j-1], r[j]) in edges[j] for j in range(3))
               for r in SYMBOLS) == len(layer)


def layers(prefix=(), first=0):
    # Validity passes to subsets, so an invalid prefix has no valid extension.
    yield prefix
    for i in range(first, len(SYMBOLS)):
        child = prefix + (SYMBOLS[i],)
        if valid(child):
            yield from layers(child, i+1)


def omission(row, k):
    x, y, z = ((0, 1 << j, 7 ^ (1 << j), 7)[k] for j in row)
    return ((y << 3) | ((7 ^ z) << 6),
            (z << 6) | (7 ^ x),
            x | ((7 ^ y) << 3))


def hits(rows):
    # Include all pairs, even two labels in the same center group.
    return tuple(sum(1 << i for i, pair in enumerate(PAIRS)
                     if all(row[s] & pair for row in rows)) for s in range(3))


def orbit(support):
    for perms in product(permutations(range(3)), repeat=3):
        bit = [1 << (3*s+j) for s, perm in enumerate(perms) for j in perm]
        yield frozenset(tuple(sum(b for j, b in enumerate(bit) if u >> j & 1)
                              for u in row) for row in support)


def verify():
    groups = {}
    for layer in layers():
        groups.setdefault(len(layer), []).append(layer)
    sizes = {n: len(g) for n, g in groups.items()}
    if sizes != {0: 1, 1: 27, 2: 270, 3: 1062, 4: 1188, 5: 216, 6: 36}:
        raise ArithmeticError(f"unexpected layer counts {sizes}")
    print("Valid interior layers by size", sizes)

    # With at most six rows per interior layer, both need at least four.
    choices = {}
    for k in range(4):
        for n in ((0, 1) if k in (0, 3) else (4, 5, 6)):
            candidates = groups[n][:1] if k in (0, 3) else groups[n]
            masks = [tuple(omission(r, k) for r in layer) for layer in candidates]
            choices[k, n] = [(rows, hits(rows)) for rows in masks]
    five = {k: {frozenset(rows) for rows, _ in choices[k, 5]} for k in (1, 2)}
    for family in five.values():
        if family != set(orbit(next(iter(family)))):
            raise ArithmeticError("five-row layers do not form a single orbit")

    accepted = set()
    partners = Counter()
    for counts in product((0, 1), (4, 5, 6), (4, 5, 6), (0, 1)):
        if sum(counts) < 12:
            continue
        total = kept = 0
        for candidate in product(*(choices[k, n] for k, n in enumerate(counts))):
            total += 1
            rows, masks = zip(*candidate)
            if all(a & b & c & d for a, b, c, d in zip(*masks)):
                kept += 1
                accepted.add(frozenset(r for layer in rows for r in layer))
                partners[frozenset(rows[1])] += 1
        print(counts, "tested", total, "accepted", kept)
    if partners != Counter(five[1]) or accepted != set(orbit(TWELVE)):
        raise ArithmeticError("classification differs from the twelve-row orbit")
    print(len(accepted), "supports, one per five-row first layer, one orbit of TWELVE")


if __name__ == "__main__":
    verify()
