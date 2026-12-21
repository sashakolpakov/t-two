"""Cyclic batches for the free-origin narrow LITA tapes of orders 18 and 20.

Run python3 -B -S larger_groups.py to check every term and all three cuts.
The ordinary labels form Z/d. Form each batch by translating all entries
of one template by the same amount. The extra vertex d stays fixed.
Closing edges stand for triangles through d. Path edges include both
orientations and every rotation. No piece is split. Boundary and center
terms are outside interior(d).
"""
from collections import Counter
from itertools import combinations
from math import comb


def templates(d):
    """Return orbit length, ordinary triples, closing edges and path edges."""
    # The main template takes triples from five labels. Avoid successive
    # translates of one triple. The actual choices represent distinct
    # cyclic gap sequences, with the few omitted types covered below.
    if d == 9:
        # The eight representatives leave just the gap type of 016 and
        # the equilateral triangles. The latter are cosets of {0,3,6}.
        five = combinations((0, 1, 2, 3, 5), 3)
        yield 9, list(five)[2:], [], []
        # Distances 1, 2 and 4 each generate nine edges. The remaining
        # distance 3 is exactly the three edges within each coset.
        edges = [(0, 1), (0, 2), (1, 6)]
        yield 9, [(0, 1, 6)], edges, edges
        coset = (0, 3, 6)
        edges = list(combinations(coset, 2))
        yield 3, [coset], edges, edges
    elif d == 10:
        # Nine full orbits leave 017, 027 and 024. Use a single triangle
        # for all edges at distances 1, 3 and 4 in both edge families.
        five = combinations((0, 1, 2, 3, 6), 3)
        yield 10, list(five)[1:], [], []
        triangle = (0, 1, 7)
        edges = list(combinations(triangle, 2))
        yield 10, [triangle], edges, edges
        # A half-turn fixes the diameter 27 and pairs the triangles and
        # the two distance-2 closing edges. Five translates suffice.
        yield (5, [(0, 2, 7), (2, 5, 7), (0, 2, 4), (5, 7, 9)],
               [(0, 2), (5, 7), (2, 7)], [(2, 7)])
        # Distance-2 paths are the two cosets of the even five-cycle.
        yield 2, [], [], [(0, 2), (2, 4), (4, 6), (6, 8), (0, 8)]
    else:
        raise ValueError("expected 9 or 10 ordinary labels")


def translate(group, d, j):
    return tuple([tuple(sorted((x+j) % d for x in piece)) for piece in family]
                 for family in group)


def interior(d):
    return [translate(group, d, j) for period, *group in templates(d)
            for j in range(period)]


def width(group):
    # Eight cut wires for every distinct ordinary pair used anywhere.
    # Closing and path endpoint wires cost seven and five per label.
    triangles, closing, paths = group
    edges = set(closing + paths)
    for t in triangles:
        edges.update(combinations(t, 2))
    return (8*len(edges) + 7*len({i for e in closing for i in e})
            + 5*len({i for e in paths for i in e}))


def positions(d, group):
    triangles, closing, paths = group
    triples = list(combinations(range(d+1), 3))
    pairs = list(combinations(range(d), 2))
    for t in triangles + [e+(d,) for e in closing]:
        start = 16*triples.index(t)
        yield from range(start, start+16)
    for e in paths:
        start = 16*len(triples) + 24*pairs.index(e)
        yield from range(start, start+24)


def verify(d):
    from affine_planes import extract
    from shear_potential import axis

    groups = interior(d)
    for j, size in enumerate((3, 2, 2)):
        # Each full edge or triple family occurs once across all batches.
        assert sorted(piece for group in groups for piece in group[j]) == list(
            combinations(range(d), size))
    for period, *group in templates(d):
        assert d % period == 0
        assert all(sorted(a) == sorted(b) for a, b in
                   zip(group, translate(group, d, period), strict=True))
    batches = [list(positions(d, group)) for group in groups]
    end = 16*comb(d+1, 3) + 24*comb(d, 2)
    assert sorted(i for batch in batches for i in batch) == list(range(end))
    costs = Counter((len(batch), width(group)) for batch, group in
                    zip(batches, groups, strict=True))
    assert costs == {
        9: {(128, 80): 9, (136, 80): 9, (136, 60): 3},
        10: {(144, 80): 10, (136, 60): 10, (136, 110): 5, (120, 65): 2},
    }[d]
    widths = list(map(width, groups))
    assert sum(widths) == {9: 1620, 10: 2080}[d]
    for slot in range(3):
        tape = axis(2*d, slot, pin=False, narrow=True)
        assert len(tape.outputs) == end + 26*d + 10
        cut = tape.n + sum(sum(tape.totals[key]) for key in
                           ("ordinary inputs", "border", "margins"))
        # Count actual signed dependencies without assuming the edge
        # support formula. A shared wire and its negative cost one read.
        gates = 0
        for batch, expected in zip(batches, widths, strict=True):
            keys, sub = extract(tape, cut, [tape.outputs[i] for i in batch])
            assert len(keys) == expected
            gates += len(sub.gates)
        _, unbatched = extract(tape, cut, tape.outputs[:end])
        assert gates == len(unbatched.gates)
    print("order", 2*d, "interior batches", len(groups), "products", end,
          "width per slot", sum(widths), "separate terms", 26*d+10)
    print("  (products, width) multiplicities", dict(costs))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    for d in (9, 10):
        verify(d)
