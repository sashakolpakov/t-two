"""Construct and validate a sparse two-cube packing from arbitrary row supports.

Inputs are iterables of coordinate pairs. No dense arrays are used.
The matching is greedy. The grid for each selected pair is optimal.
"""
from collections import defaultdict
from itertools import combinations, product
from math import comb
from random import Random


def capacity(p, q):
    return min(p*(q//2), q*(p//2))//2


def rectangles(rows, cols):
    # Put potential pivots last. The even grid uses only nonpivots.
    p, q = len(rows), len(cols)
    t = (min(p, q)-1)//4 if p%2 and q%2 else 0
    for i in range(0, p-1, 2):
        for j in range(0, q-1, 2):
            if i//4 == j//4 and i//4 < t:
                continue
            yield rows[i:i+2], cols[j:j+2]
    for a in range(0, 4*t, 4):
        r = [rows[-1], *rows[a:a+4]]
        c = [*cols[a:a+3], cols[-1], cols[a+3]]
        for s in range(5):
            yield (r[s], r[(s+1)%5]), (c[s], c[(s+2)%5])


def incidence(edges):
    neighbors = defaultdict(set)
    for i, h in edges:
        neighbors[i].add(h)
    common = defaultdict(list)
    for i in sorted(neighbors):
        for pair in combinations(sorted(neighbors[i]), 2):
            common[pair].append(i)
    return common


def pack(left, right):
    """Yield (rows, inner, columns) triples, each containing two labels per axis."""
    rows = incidence(left)
    cols = incidence((j,h) for h,j in right)
    weights = {e: capacity(len(rows[e]),len(cols[e])) for e in rows.keys() & cols.keys()}
    used = set()
    for pair in sorted(weights, key=lambda e: (-weights[e], e)):
        if not weights[pair] or used.intersection(pair):
            continue
        used.update(pair)
        for r, c in rectangles(rows[pair],cols[pair]):
            yield tuple(r), pair, tuple(c)


def validate(left, right):
    used = set()
    for r,h,c in pack(left, right):
        tile = set(product(r,h,c))
        assert len(tile) == 8 and used.isdisjoint(tile)
        assert all((i,t) in left and (t,j) in right for i,t,j in tile)
        used.update(tile)
    return len(used)//8


def check():
    for p, q in product(range(41), repeat=2):
        cells = [cell for r,c in rectangles(range(p),range(q)) for cell in product(r,c)]
        assert len(cells) == 4*capacity(p,q) and len(set(cells)) == len(cells)
    rng = Random(20261222)
    for n in range(2,28):
        for _ in range(10):
            a,b = ({ij for ij in product(range(n),repeat=2) if rng.random()<.32} for _ in range(2))
            validate(a,b)
    for q in range(4,41):
        # The two subindices of each coarse inner block share all four
        # neighboring rows and columns, giving 4q cubes out of 32q paths.
        x,h,y=(rng.sample(range(2*q),2*q) for _ in range(3))
        def edges(u,v):
            return {(u[i],v[j]) for i,j in product(range(2*q),repeat=2)
                    if (j//2-i//2)%q in (0,1)}
        assert validate(edges(x,h),edges(h,y)) == 4*q
    print("Verified 1,681 local constructions, 260 irregular masks and 37 relabeled cycles.")
    print("Expected candidate cubes at n=8192, r=6:",comb(6,2)**4/comb(8192,2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    check()
