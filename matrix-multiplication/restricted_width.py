"""A thin layer of dual projections for the free-origin LITA lift.

Run python3 -B -S restricted_width.py. Uses the exact signed-map compiler
and full tensor certificate from lift_orbits. All calculations are integers.

Write n = b*k + 2*m*32 and K = k+32. Regard each axis as k ordinary
positions of b labels and 32 thin positions of 2m labels. In axis j,
use U_j and V_j to embed these into K positions of b labels. Ordinary
positions see the identity, thin positions use the two bases below.
V_j^T U_j = I. Feed U_j X V_{j+1}^T into the three cyclic slots, including
the formal test slot. Cancelling the three pairs proves the trace identity.

At a rank term, omit an axis's last 32 positions whenever either incident
linear form vanishes there. Every discarded coordinate in the trilinear
contraction is zero. After multiplying the retained rectangles, extend
by zeros, transpose the test map, and decode by V_0^T Z U_2. This gives
the original product, even though Z itself may have changed.

All outer linear gates are charged on the full K by K square. Copies,
zero fills and permutations are free in the arithmetic model. The eight
possible child shapes use whole 32-wide panels, including their repeated
register transforms and initial additions to zero. No batching repeats,
memory transfers, kernel launch costs or execution times are modeled.
"""
from collections import Counter
from itertools import product
import json
from math import lcm

import lift_orbits
from retained_wide import lower


# n, base, previously timed lift base, batched gates, expected restricted total
CASES = (
    (8192, 20, 16, 16457, 526303303680),
    (9216, 22, 18, 22187, 722171785216),
    (10240, 26, 20, 29111, 978148404224),
)


def bases(d, m, axis, grouped):
    """Columns represented by disjoint sets of nonzero row indices.

    Representatives are consecutive. All but the last class are singletons.
    The last absorbs every unrepresented label when grouped. The control
    keeps just the same representatives, i.e. ordinary coordinate padding.
    """
    start = axis*min(m, d//3)
    reps = [(start+i) % d for i in range(m)]
    groups = [(i,) for i in reps]
    if grouped:
        groups[-1] = tuple(i for i in range(d) if i not in reps[:-1])
    u = [tuple(d+i for i in g) for g in groups]+[(i,) for i in reps]
    v = [(d+i,) for i in reps]+groups
    for cols in (u, v):
        assert sum(map(len, cols)) == len(set().union(*cols))
        assert all(0 <= i < 2*d for col in cols for i in col)
    for i, x in enumerate(v):
        for j, y in enumerate(u):
            assert len(set(x).intersection(y)) == int(i == j)
    return u, v


def support(program, b, cols, rows):
    """Test every coefficient in one projected direction.

    Test each basis vector against all b unrestricted opposite coordinates.
    A base-B digit is a subset sum in an integer row, so its absolute value
    is at most that row's one-norm bound. B strictly exceeds the bound.
    A packed zero therefore forces all digits zero by successive division.
    The opposite side can subsequently be restricted without losing a zero.
    """
    bits = max(program.bound).bit_length()
    live = bytearray(len(program.den))
    for col in cols:
        data = [0]*(b*b)
        for i in col:
            for j in range(b):
                data[i*b+j if rows else j*b+i] = 1 << (j*bits)
        for t, value in enumerate(program.forward(data)):
            if value:
                live[t] = 1
    return live


def widths(maps, b, pairs):
    """Coordinate bits in order (row, contraction, column)."""
    masks = []
    for j, (u, v) in enumerate(pairs):
        a = support(maps[j], b, u, True)
        c = support(maps[j-1], b, v, False)
        masks.append([x & y for x, y in zip(a, c, strict=True)])
    return list(zip(*masks, strict=True))


def output_check(maps, b, pairs, shapes):
    """Exercise the actual restricted transpose on a tiny nonsymmetric case.

    Replace k and 32 by one position each. The packed proofs handle general
    inputs. This extra fixture checks the orientation, cropping and decoder.
    """
    identity = [(i,) for i in range(b)]
    def embedded(cols):
        return [identity, cols]

    n = b+len(pairs[0][0])
    def entry(slot, i, j):
        return ((3+slot)*i + 7*j + (1+slot)*i*j + 5*slot) % 31 - 15

    def slot_data(slot, row, col):
        data = [0]*(b*b)
        us = embedded(pairs[slot][0])[row]
        vs = embedded(pairs[slot+1][1])[col]
        for i, left in enumerate(us):
            for j, right in enumerate(vs):
                value = entry(slot, i+b*row, j+b*col)
                for a, c in product(left, right):
                    data[a*b+c] = value
        return maps[slot].forward(data)

    left, right = ({(i, j): slot_data(slot, i, j)
                    for i, j in product(range(2), repeat=2)} for slot in (0, 1))
    divisors = [a*g*c for a, g, c in zip(*(p.den for p in maps), strict=True)]
    common = lcm(*divisors)
    for row, col in product(range(2), repeat=2):
        terms = [0]*len(shapes)
        for t, (x, y, z) in enumerate(shapes):
            if row <= x and col <= z:
                terms[t] = common//divisors[t]*sum(
                    left[row, h][t]*right[h, col][t] for h in range(1+y))
        tr = maps[2].transpose(terms)
        for i, vs in enumerate(embedded(pairs[0][1])[row]):
            for j, us in enumerate(embedded(pairs[2][0])[col]):
                got = sum(tr[c*b+a] for a, c in product(vs, us))
                want = sum(entry(0, i+b*row, h)*entry(1, h, j+b*col)
                           for h in range(n))
                assert got == common*want
    return n


def panel(x, y, z):
    """One rectangular Strassen digit with 16-wide output panels."""
    assert all(t > 0 and t % 2 == 0 for t in (x, y, z))
    a, h, c = x//2, y//2, z//2
    dots = 14*a*h*c
    forms = 5*a*h*((c+15)//16) + 5*h*c*((a+15)//16) + 8*a*c
    return dots, forms


def uniform(base, sides, gates):
    rank = (base**3+9*base**2+17*base+12)//3+6
    return gates*sides**2 + rank*sum(panel(sides, sides, sides))


def standard(n, depth):
    h = n//2**depth
    assert h*2**depth == n
    return h*h*(7**depth*(2*h-1)+6*(7**depth-4**depth))


def verify(n, b, prior_b, prior_gates, expected):
    d = b//2
    k = n//(32*b)*32
    K = k+32
    m, rem = divmod(n-k*b, 64)
    assert not rem and b == 2*d and 0 < m < d
    cert = lift_orbits.verify(b)
    maps, gates = zip(*lift_orbits.integer_maps(b), strict=True)
    L = sum(gates)+cert["terms"]-b*b
    assert L == cert["outer"] and list(gates) == cert["forward"]
    outer = L*K*K
    records = {}
    for grouped in (False, True):
        pairs = [bases(d, m, j, grouped) for j in range(3)]
        shapes = widths(maps, b, pairs)
        assert len(shapes) == cert["terms"]
        fixture = output_check(maps, b, pairs, shapes)
        counts = Counter(shapes)
        dots = forms = 0
        for bits, count in counts.items():
            x, y, z = (k+32*u for u in bits)
            assert min(x, y, z) >= k and max(x, y, z) <= K
            dot, form = panel(x, y, z)
            dots += count*dot
            forms += count*form
        # First reduce rows of the bK by bK product, then columns of n by bK.
        # Each thin position has just one class with more than one element.
        decode = 32*(d-m)*(b*K+n) if grouped else 0
        records["dual" if grouped else "coordinate"] = dict(
            counts={"".join(map(str, s)): counts[s] for s in product((0, 1), repeat=3)},
            check_order=fixture, outer=outer, dots=dots, panel_maps=forms,
            decode=decode, total=outer+dots+forms+decode)

    # The free-map envelope uses the candidate's own minimum contracted
    # length. Six full splits violate this floor, so show that price too.
    free = n*n*lower(n, k//2)
    assert free == 7**5*(n//32)**2*(n//16-1)
    assert n//64 < k//2 <= n//32 and n == prior_b*512
    references = dict(
        same_base_full_panels=uniform(b, K, L),
        same_base_partial_panels=uniform(b, 2*((n+2*b-1)//(2*b)), L),
        timed_lift_256=uniform(prior_b, 512, prior_gates),
        free_maps_min_contraction=int(free),
        standard_five=standard(n, 5), standard_six=standard(n, 6))
    total = records["dual"]["total"]
    assert total == expected and total < records["coordinate"]["total"]
    assert total < min(references[key] for key in
                       ("same_base_full_panels", "timed_lift_256", "free_maps_min_contraction"))
    return dict(n=n, base=b, terms=cert["terms"], k=k, K=K, groups=m,
                shifts=[j*min(m, d//3) for j in range(3)], outer_gates=L,
                min_contraction=k//2, references=references, **records)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    print(json.dumps([verify(*case) for case in CASES], indent=2, sort_keys=True))
