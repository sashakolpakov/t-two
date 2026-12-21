"""Exact checks for pairing two products via a cube and its three faces.

Run python3 -B -S check_pair_faces.py. This checks the algebra and counts
a schedule which shares all margins and outer forms. A streamed shader
may regenerate forms. Its extra operations require a separate count.

In a pair of t by t block products, let X,Y,Z run from 1 to t. Form

    [A+(Z,X) + A-(X,Y)] [B+(X,Y) + B-(Y,Z)]

and send this product to C+(Z,Y) and C-(X,Z). On each axis extend the
one slot common to both orientations by the negative sum at 0. Extend
its partners by zero there. The common slots on X,Y,Z are A,B,C, with
C viewed as an output test. The pairing of a difference e_i-e_0 with
e_j is delta_ij. In each mixed orientation at least one axis occurs in
its common slot only, so the sum on that axis is zero. Two or more
zero coordinates kill a whole slot. The three single-zero faces below
are therefore sufficient for every t and arbitrary ordered blocks.
"""
from collections import Counter
from itertools import product

from cycle_bound import CODES, omissions


def check_six_labels():
    """Group the six-label expansion by the three omitted own bits.

    A repeated omission kills a term under the original weighted maps.
    In each even group, keep only the two diagonal codes in each slot.
    Their own labels give ordinary matrix indices. The other three labels
    give the cube. Only after this restriction can we change to the
    simpler difference and copy maps used here.
    """
    edges = {c: omissions(c) for c in CODES}
    slots = range(3)
    groups = {a: [] for a in CODES}
    for triple in product(CODES, repeat=3):
        order = sum((edges[c][s] for s, c in enumerate(triple)), ())
        if sorted(order) != list(range(6)):
            continue
        a = tuple(next(j % 2 for j in edges[c][s] if j//2 == s)
                  for s, c in enumerate(triple))
        blocks = tuple(c[:s] + c[s+1:] for s, c in enumerate(triple))
        axes = tuple(order.index(j) for c in triple for row in edges[c] for j in row)
        sign = (-1)**sum((sum(c) % 2)*(c[0] ^ c[2]) for c in triple[:2])
        groups[a].append((triple, blocks, axes, sign))

    for a, rows in groups.items():
        assert len(rows) == 2
        if sum(a) % 2:
            # Same arguments and ordered labels after a common relabeling.
            assert rows[0][1:3] == rows[1][1:3]
            assert {row[3] for row in rows} == {-1, 1}
            continue
        assert all(len(set(row[0])) == 1 and row[3] == 1 for row in rows)
        p, n = sorted((row[0][0] for row in rows), key=lambda c: sum(c) % 2)
        assert n == tuple(1-b for b in p)
        own = tuple(2*s+a[s] for s in slots)
        x, y, z = (j ^ 1 for j in own)
        assert edges[p] == ((own[0], y), (own[1], z), (own[2], x))
        assert edges[n] == ((z, own[0]), (x, own[1]), (y, own[2]))
        # O_1, O_2, O_0 give the row, inner and column index respectively.
        # After bundling the own labels into blocks their partners are
        # (Z,X,Y) in the positive and (X,Y,Z) in the negative product.
        for triple in product((p, n), repeat=3):
            lone = []
            for s, j in enumerate((x, y, z)):
                active = {i for i, c in enumerate(triple) if j not in edges[c][i]}
                assert s in active
                if active == {s}:
                    lone.append(s)
            assert len(lone) == int(len(set(triple)) > 1)


def terms(t):
    """Yield sign, left sum, right sum, list of output destinations."""
    d = range(t)
    for x, y, z in product(d, repeat=3):
        yield (1, (('+', z, x), ('-', x, y)), (('+', x, y), ('-', y, z)),
               (('+', z, y), ('-', x, z)))
    for y, z in product(d, repeat=2):
        # X face
        a = [('+', z, u) for u in d] + [('-', u, y) for u in d]
        yield -1, a, (('-', y, z),), (('+', z, y),)
    for x, z in product(d, repeat=2):
        # Y face
        b = [('+', x, u) for u in d] + [('-', u, z) for u in d]
        yield -1, (('+', z, x),), b, (('-', x, z),)
    for x, y in product(d, repeat=2):
        # Z face. Sum rows and columns of A-(X,Y) B+(X,Y).
        dest = [('+', u, y) for u in d] + [('-', x, u) for u in d]
        yield -1, (('-', x, y),), (('+', x, y),), dest


def check_pair(t):
    """Compare coefficients of ordered words A_i B_j at every output."""
    actual = Counter()
    leaves = 0
    for sign, a, b, dest in terms(t):
        leaves += 1
        for word in product(a, b, dest):
            actual[word] += sign
    expected = Counter(((s, i, k), (s, k, j), (s, i, j))
                       for s in '+-' for i, k, j in product(range(t), repeat=3))
    assert {word: n for word, n in actual.items() if n} == dict(expected)
    assert leaves == t**3 + 3*t**2
    return leaves


def check_strassen():
    """Signed indices are one-based, with input and output in row order."""
    left = ((1, 4), (3, 4), (1,), (4,), (1, 2), (3, -1), (2, -4))
    right = ((1, 4), (1,), (2, -4), (3, -1), (4,), (1, 2), (3, 4))
    out = ((1, 4, -5, 7), (3, 5), (2, 4), (1, -2, 3, 6))
    for h, row in enumerate(out):
        words = Counter()
        for p in row:
            for i, j in product(left[abs(p)-1], right[abs(p)-1]):
                words[abs(i)-1, abs(j)-1] += 1 if p*i*j > 0 else -1
        assert {ij: v for ij, v in words.items() if v} == {
            (2*(h//2)+k, 2*k+h % 2): 1 for k in range(2)}
    return sum(len(row)-1 for rows in (left, right, out) for row in rows)


def shared_cost(t, k):
    """One outer Strassen digit, three pairs, one standard remainder.

    t is the number of tiles along one half of a matrix of side 2tk.
    The remainder uses log2(t) more standard digits. Each paired input
    has t^3 ordinary additions, two t-vectors of margins, and t^2 joins.
    Each paired output reduces t products per tile, subtracts two faces,
    and uses one t-vector of margins of the third face.
    """
    assert t >= 1 and t & (t-1) == 0 and k >= 1
    pair = check_pair(t)
    forward = t**3 + 2*t*(t-1) + t**2
    backward = t**2*(t-1) + 2*t**2 + t*(t-1)
    maps = 2*(forward + backward)
    assert maps == 4*t**3 + 10*t**2 - 6*t
    binary = check_strassen()
    assert binary == 18
    linear = binary*t*t + 3*maps
    width, remaining = t, 1
    while width > 1:
        width //= 2
        linear += remaining*binary*width**2
        remaining *= 7
    leaves = 3*pair + remaining
    return dict(order=2*t*k, leaf=k, per_pair=pair, remainder=remaining,
                leaves=leaves, products=leaves*k**3, linear=linear*k*k,
                total=(linear + leaves*(2*k-1))*k*k)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    check_six_labels()
    for side in (1, 2, 3, 4, 16):
        check_pair(side)
    cost = shared_cost(8, 512)
    assert cost == dict(order=8192, leaf=512, per_pair=704, remainder=343,
                        leaves=2455, products=329504522240, linear=2816999424,
                        total=661182480384)
    print("Six-label restriction and ordered products verified.")
    print("Shared schedule", cost)
