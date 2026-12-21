"""A 1,096-wire schedule and a 1,027 lower bound for the order-16 cut.

Count the sum of the live input widths in one slot over 14 batches.
Each has room for 144 products. Keep each 16-term triangle and each
24-term ordinary edge intact. The two final batches stay separate.
The lower bound allows arbitrary assignments of these pieces. It does
not address changing the cut, splitting pieces or changing the batch count.

Run python3 -B -S irregular_cut.py for the exact certificate.
"""
from itertools import combinations
from math import comb

import plane_incidence as pi


# Every first batch contains the four triangles of a translate of 0124.
# An extra index i assigns triangle {i, i+1 mod 7, 7} to that batch.
# Each two-digit word denotes an edge closed by vertex 8.
EXTRA = ((0,), (1, 2), (), (3, 4), (), (5, 6), ())
CLOSING = ("02 07 12 17", "25 27 35", "23 24 26 34 36", "04 37 47",
           "14 15 45 46 56", "05 57 67", "01 03 06 13 16")
WIDTHS = [92, 100, 76, 100, 76, 100, 76] + [68]*7


def groups():
    for j, (extra, closing) in enumerate(zip(EXTRA, CLOSING, strict=True)):
        vertices = pi.rotate((0, 1, 2, 4), j)
        triangles = list(combinations(vertices, 3))
        triangles.extend(pi.rotate((0, 1, 7), i) for i in extra)
        yield triangles, [tuple(map(int, e)) for e in closing.split()], []
    # Retain the seven translates of the path template.
    yield from list(pi.shifts())[1::2]


def batches():
    return [pi.pieces(group) for group in groups()] + pi.ap.batches()[-2:]


def width(group):
    triangles, closing, paths = group
    edges = set(closing + paths)
    for triangle in triangles:
        edges.update(combinations(triangle, 2))
    return (8*len(edges) + 7*len({i for e in closing for i in e})
            + 5*len({i for e in paths for i in e}))


def lower_bound():
    """Minimize a relaxation over every sequence of 14 full batch types."""
    # A minimum positive degree d in a graph with e edges satisfies
    # d(d+1) <= 2e. Removing that vertex loses at most C(d,2) triangles.
    triangles = [0]
    for e in range(1, 29):
        triangles.append(max(comb(d, 2) + triangles[e-d] for d in range(1, 8)
                             if d*(d+1) <= 2*e))
    vertices = [next(v for v in range(9) if comb(v, 2) >= e) for e in range(10)]

    # There are 56 ordinary triangles, 28 closing edges and 28 path edges.
    # Their sizes total 14*144. Hence 2a+2b+3c=18 in each batch and c is even.
    types = []
    for c in range(0, 7, 2):
        for b in range(10-3*c//2):
            a = 9-b-3*c//2
            e = max(b, c, next(i for i, limit in enumerate(triangles) if limit >= a))
            floor = 8*e + 7*vertices[b] + 5*vertices[c]

            # In each closing-edge graph give each nonisolated vertex one
            # credit, one more for degree >=4 and another for degree 7.
            # This is ceil(degree/3). Each vertex has total degree 7
            # across batches, so at least 8*3 credits are required.
            #
            # If v=vertices[b]+delta vertices occur and b<=6, at most
            # one has degree >=4 (two would require seven edges). Such a
            # vertex forces v>=5, hence delta>=1. For b>=7 the degree sum
            # is <=18, so at most four vertices have degree >=4 and at
            # most one has degree 7 (two would require thirteen edges).
            # In both cases credits <= allowance + 2*delta. Each unit
            # of delta costs seven additional cut wires above the floor.
            allowance = vertices[b] + 5*(b >= 7)
            types.append((b, c, floor, allowance))
    assert len(types) == 22

    # Keep closing and path counts and total allowance capped at 24.
    # The remaining size test only rules out negative ordinary counts.
    dp = {(0, 0, 0): 0}
    for remaining in reversed(range(14)):
        following = {}
        for (x, y, h), price in dp.items():
            for b, c, floor, allowance in types:
                u, v = x+b, y+c
                if u > 28 or v > 28 or 2*(28-u)+3*(28-v) > 18*remaining:
                    continue
                key = u, v, min(24, h+allowance)
                if key not in following or price+floor < following[key]:
                    following[key] = price+floor
        dp = following
    assert all((x, y) == (28, 28) for x, y, _ in dp)
    return min(price + 7*((24-h+1)//2) for (_, _, h), price in dp.items())


def verify():
    schedule = batches()
    assert list(map(len, schedule)) == [144]*14 + [104, 114]
    assert sorted(i for batch in schedule for i in batch) == list(range(2234))
    assert list(map(width, groups())) == WIDTHS and sum(WIDTHS) == 1096
    # Compare the combinatorial counts with the actual three signed DAGs.
    reference = pi.ap.prices()
    for slot in range(3):
        assert pi.proof(slot) == 44
        layer = pi.ap.layer(slot)
        tape = layer.full
        cut = tape.n + sum(sum(tape.totals[key]) for key in
                           ("ordinary inputs", "border", "margins"))
        parts = [pi.ap.extract(tape, cut, [tape.outputs[i] for i in batch])
                 for batch in schedule]
        assert [len(keys) for keys, _ in parts] == WIDTHS + [55, 55]
        assert len(set().union(*(set(keys) for keys, _ in parts))) == 327
        assert (len(layer.front.gates) + sum(len(sub.gates) for _, sub in parts)
                == reference["forward"][slot])
    # Two input reads and the output read/write, with the first write free
    # of any read. Retain the 110 boundary wires in each slot.
    words = 3*(256+327) + 3*2234 + 4*(sum(WIDTHS)+110) - 327
    assert words == 12948
    bound = lower_bound()
    assert bound == 1027
    print("14 full batches, all 2,234 terms, three slots, unchanged forward gate counts")
    print("Width lower bound", bound, "witness", sum(WIDTHS), "map words", words)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify()
