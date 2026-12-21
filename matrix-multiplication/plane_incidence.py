"""Prove the live widths of the order-16 cut independently of its batching."""
from collections import Counter
from itertools import combinations, product
from math import comb

import affine_planes as ap


def proof(slot):
    # Each raw cut wire is classified by the set of pieces that use it.
    # A piece is an ordinary triangle, one containing vertex 8, or all
    # ordinary path terms on an edge. The last ten center terms and
    # 208 boundary terms have a fixed separate schedule.
    t = ap.layer(slot).full
    cut = t.n+sum(sum(t.totals[key]) for key in ("ordinary inputs","border","margins"))
    support = {}

    def wire_set(start,length):
        args,_ = ap.extract(t,cut,t.outputs[start:start+length])
        return set(args)

    for j,row in enumerate(combinations(range(9),3)):
        support[row] = wire_set(j*16,16)
    for j,row in enumerate(combinations(range(8),2)):
        support[row] = wire_set(1344+j*24,24)
    expected = Counter()
    for pair in combinations(range(8),2):
        key = frozenset(row for row in support if set(pair)<=set(row))
        expected[key] += 8
    for i in range(8):
        key = frozenset(row for row in support if i in row and 8 in row)
        expected[key] += 7
        key = frozenset(row for row in support if i in row and len(row)==2)
        expected[key] += 5
    observed = Counter(frozenset(row for row,wires in support.items() if w in wires)
                       for w in set.union(*support.values()))
    assert observed==expected
    assert [len(wire_set(2016,104)),len(wire_set(2120,114))]==[55,55]
    # Any packing of all the pieces into 14 batches of capacity 144 is
    # full. Complete pieces have sizes 16,16,24 so each batch has an
    # even number of edge pieces. Handle incidence of pieces separately.
    for vertices,edges in ap.incident_planes():
        triangles = list(combinations(vertices,3))
        rows = triangles+[p+(8,) for p in edges]+edges
        assert len(set.union(*(support[row] for row in rows)))==84
    return len(observed)


# Two templates under translation on seven labels, fixing ordinary label 7
# and closing label 8. Tuples stand for triples, closing edges and path edges.
TEMPLATES = (
    (((0,1,2),(0,1,4),(0,1,7),(0,2,4),(1,2,4)), ((1,2),(1,4),(1,7),(2,4)), ()),
    (((0,1,5),(0,5,7),(1,5,7)), (), ((0,1),(0,5),(0,7),(1,5))),
)


def rotate(row,j):
    return tuple(sorted((i+j)%7 if i<7 else i for i in row))


def shifts():
    for j in range(7):
        for t,b,c in TEMPLATES:
            yield tuple([rotate(row,j) for row in piece] for piece in (t,b,c))


def pieces(rows):
    t,b,c = rows
    triangles = list(combinations(range(9),3))
    pairs = list(combinations(range(8),2))
    positions = [triangles.index(row)*16+h for row in t+[e+(8,) for e in b]
                 for h in range(16)]
    positions += [1344+pairs.index(e)*24+h for e in c for h in range(24)]
    assert len(positions)==144
    return positions


def batches():
    groups = [pieces(row) for row in shifts()]+ap.batches()[-2:]
    assert sorted(sum(groups,[]))==list(range(2234))
    return groups


def solve_widths():
    # Vertex count for e graph edges. To bound ordinary triangles on e
    # edges, remove a nonisolated vertex of minimum positive degree d.
    # There are at least d+1 nonisolates. It lies in <= choose(d,2)
    # triangles. This recurrence bounds every simple graph.
    def vertices(e):
        return next(s for s in range(9) if comb(s,2)>=e)
    bound = [0]
    for e in range(1,29):
        bound.append(max(comb(d,2)+bound[e-d] for d in range(1,8) if d*(d+1)<=2*e))
    assert bound[:11]==[0,0,0,1,1,2,4,4,5,7,10]
    def floor(a,b,c):
        edges = max(b,c,next(i for i,t in enumerate(bound) if t>=a))
        return 8*edges+7*vertices(b)+5*vertices(c)
    possibilities = {(a,b,c):floor(a,b,c)
                     for a,b,c in product(range(9),range(5),range(5))
                     if 2*a+2*b+3*c==18}
    costs = {key:p+possibilities[8-a,4-b,4-c] for key,p in possibilities.items()
             for a,b,c in [key] if (8-a,4-b,4-c) in possibilities}
    assert min(costs.values())==160
    assert floor(4,2,2)==84
    return costs


def verify():
    for slot in range(3):
        assert proof(slot)==44
        t = ap.layer(slot).full
        cut = t.n+sum(sum(t.totals[k]) for k in ("ordinary inputs","border","margins"))
        specs = [ap.extract(t,cut,[t.outputs[p] for p in batch]) for batch in batches()]
        assert [len(keys) for keys,_ in specs]==7*[92,68]+[55,55]
        assert sum(len(s.gates) for _,s in specs)+cut-t.n==ap.prices()["forward"][slot]
    print("Verified cut supports, incident width 84, two-orbit minimum",min(solve_widths().values()))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify()
