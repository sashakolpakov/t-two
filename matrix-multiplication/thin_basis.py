"""Exact thin projections and a common input basis for rectangular leaves.

Run python3 -B -S thin_basis.py. No NumPy, Metal, or saved results are used.

Treat each local axis as consecutive pairs. Its first k positions carry b
labels and the last pair carries 2m labels. Embed the latter by U and V,
with V^T U = I. The three trace slots use U_j X_j V_{j+1}^T. Their trace
is unchanged. At a rank term omit the last pair on an axis if either
incident form is identically zero there. Every omitted summand vanishes.

Both input arrays first undergo S(a,b,c,d) = (a,a+b,c+d,d) within each
pair of rows and columns. Embeddings and outer gates act on labels only.
They commute with S, and every crop preserves complete pairs. Thus the
seven register products recover the *untransformed* cropped block product.
Extend by zeros, transpose the original test map, and decode by V_0^T Z U_2.

The arithmetic includes unbatched full-square outer maps, two input passes
including discarded sums, initial additions into zero, repeated panel forms
and decoding. Partial 16-wide panels evaluate useful entries only. Copies,
permutations and zero fills are free. No transfer or runtime estimate.
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from math import lcm

import lift_orbits
from retained_wide import lower


CASES = (
    (8192, 20, 500375831876),
    (9216, 22, 691212065426),
    (10240, 26, 896924976832),
)
BITS = tuple(product(range(2), repeat=2))


def embedding(d, m, axis, dual):
    """Return supports of the 2m columns of U and V in order."""
    shift = axis*min(m, d//3)
    labels = [(shift+i) % d for i in range(d)]
    singles = [(i,) for i in labels[:m]]
    classes = singles.copy()
    if dual:
        classes[-1] = tuple(labels[m-1:])
    u = [tuple(i+d for i in group) for group in classes] + singles
    v = [(d+i,) for i in labels[:m]] + classes
    for cols in (u, v):
        # Projection uses only copies and zero fills.
        assert len(set().union(*cols)) == sum(map(len, cols))
        assert all(0 <= i < 2*d for group in cols for i in group)
    for i, x in enumerate(v):
        for j, y in enumerate(u):
            assert len(set(x).intersection(y)) == int(i == j)
    return u, v


def live(program, b, columns, row):
    """Exact support after projection in one direction.

    Take every projected basis vector against every unrestricted coordinate
    on the opposite axis. Each digit is a subset sum of coefficients of an
    integer row and is bounded by its one-norm. The larger radix makes a
    packed zero equivalent to all digit zeros by reduction and division.
    """
    bits = max(program.bound).bit_length()
    hits = bytearray(len(program.den))
    size = b*len(columns)
    for start in range(0, size, 48):
        data = [0]*(b*b)
        for t in range(start, min(size, start+48)):
            j, other = divmod(t, b)
            digit = 1 << (bits*(t-start))
            for i in columns[j]:
                data[i*b+other if row else other*b+i] = digit
        for term, value in enumerate(program.forward(data)):
            if value:
                hits[term] = 1
    return hits


def restrictions(maps, b, axes):
    flags = []
    for j, (u, v) in enumerate(axes):
        x = live(maps[j], b, u, True)
        y = live(maps[j-1], b, v, False)
        flags.append([a & c for a, c in zip(x, y, strict=True)])
    return list(zip(*flags, strict=True))


# Spell out register_basis.left/right and blocked_bench.combine to keep
# the verifier independent of the benchmark and its device dependencies.
def front(a, b, c, d):
    return a, a+b, c+d, d


def left(a, ab, cd, d):
    h = a+d
    return h, cd, a, d, ab, cd-h, ab-h


def right(a, ab, cd, d):
    h = a+d
    return h, a, ab-h, cd-h, d, ab, cd


def combine(p, q, r, s, t, u, v):
    return p+s-t+v, r+t, q+s, p-q+r+u


def register_check():
    """All 64 coefficients of the ordered multiplication digit."""
    units = [front(*(int(i == j) for j in range(4))) for i in range(4)]
    for i, j in product(range(4), repeat=2):
        pairs = zip(left(*units[i]), right(*units[j]), strict=True)
        got = combine(*(a*b for a, b in pairs))
        want = tuple(int(i//2 == r and i%2 == j//2 and j%2 == c) for r, c in BITS)
        assert got == want


def fixture(maps, b, axes, flags):
    """One ordinary pair plus one thin pair. Compare every output exactly."""
    size = b+len(axes[0][0])
    n = 2*size
    ordinary = [(i,) for i in range(b)]

    def matrix(s):
        return [[((s+4)*i+7*j+(2*s+1)*i*j+11*s) % 37 - 18
                 for j in range(n)] for i in range(n)]

    def project(raw, slot):
        # Compute S on the unembedded arrays, with adjacent physical pairs.
        transformed = [[front(*(raw[2*i+r][2*j+c] for r, c in BITS))
                        for j in range(size)] for i in range(size)]
        out = {}
        for a, c in BITS:
            rows = axes[slot][0] if a else ordinary
            cols = axes[slot+1][1] if c else ordinary
            parts = [[0]*(b*b) for _ in BITS]
            for i, us in enumerate(rows):
                for j, vs in enumerate(cols):
                    tile = transformed[a*b+i][c*b+j]
                    for r, h in product(us, vs):
                        for part, value in zip(parts, tile, strict=True):
                            part[r*b+h] = value
            out[a, c] = [maps[slot].forward(part) for part in parts]
        return out

    A, B = matrix(0), matrix(1)
    assert A[0][1] != A[1][0] and B[0][1] != B[1][0] and A != B
    X, Y = project(A, 0), project(B, 1)
    den = [a*g*c for a, g, c in zip(*(p.den for p in maps), strict=True)]
    common = lcm(*den)
    got = [[None]*n for _ in range(n)]
    for a, c in BITS:
        # Zero extension before reversing the test map. Each retained
        # rectangle sums seven accumulators over the retained inner pairs.
        values = [[0]*len(flags) for _ in BITS]
        for term, (x, y, z) in enumerate(flags):
            if a > x or c > z:
                continue
            sums = [0]*7
            for h in range(1+y):
                u = left(*(part[term] for part in X[a, h]))
                v = right(*(part[term] for part in Y[h, c]))
                for j in range(7):
                    sums[j] += u[j]*v[j]
            for part, value in zip(values, combine(*sums), strict=True):
                part[term] = value*(common//den[term])
        rows = axes[0][1] if a else ordinary
        cols = axes[2][0] if c else ordinary
        for (r, s), part in zip(BITS, values, strict=True):
            tr = maps[2].transpose(part)
            for i, vs in enumerate(rows):
                for j, us in enumerate(cols):
                    # Test-slot gradient has the block indices reversed.
                    value = sum(tr[v*b+u] for u, v in product(vs, us))
                    exact, rem = divmod(value, common)
                    assert rem == 0
                    got[2*(b*a+i)+r][2*(b*c+j)+s] = exact
    expected = [[sum(x*y for x, y in zip(row, col, strict=True))
                 for col in zip(*B, strict=True)] for row in A]
    assert got == expected and got[1][0] != got[0][1]
    data = json.dumps(got, separators=(",", ":")).encode("ascii")
    return dict(order=n, entries=n*n, output_sha256=sha256(data).hexdigest())


def leaf(a, h, c, transformed):
    """Input lengths here are halves of the retained rectangle dimensions."""
    f = 3 if transformed else 5
    dots = 14*a*h*c
    forms = f*a*h*((c+15)//16)+f*h*c*((a+15)//16)+8*a*c
    return dots, forms


def standard(n, levels):
    h, rem = divmod(n, 2**levels)
    assert not rem
    return h*h*(7**levels*(2*h-1)+6*(7**levels-4**levels))


def verify(n, b, expected):
    K = 2*((n+2*b-1)//(2*b))
    k, d = K-2, b//2
    m, rem = divmod(n-b*k, 4)
    assert not rem and 0 < m < d and b == 2*d
    cert = lift_orbits.verify(b)
    maps, gates = zip(*lift_orbits.integer_maps(b), strict=True)
    rank = cert["terms"]
    L = sum(gates)+rank-b*b
    assert L == cert["outer"] and list(gates) == cert["forward"]
    outer = L*K*K
    records = {}
    for dual in (False, True):
        axes = [embedding(d, m, j, dual) for j in range(3)]
        flags = restrictions(maps, b, axes)
        assert len(flags) == rank
        check = fixture(maps, b, axes, flags)
        counts = Counter(flags)
        dots = forms = 0
        for bits, count in counts.items():
            dot, form = leaf(*(k//2+i for i in bits), transformed=True)
            dots += count*dot
            forms += count*form
        assert min(y for _, y, _ in flags) == 0
        # First V_0^T on bK columns, then U_2 on n rows.
        decode = 2*(d-m)*(b*K+n) if dual else 0
        total = outer+2*n*n+dots+forms+decode
        records["dual" if dual else "coordinate"] = dict(
            counts={"".join(map(str, s)): counts[s] for s in product((0, 1), repeat=3)},
            fixture=check, outer=outer, front=2*n*n, dots=dots,
            panel_maps=forms, decoder=decode, total=total)
    assert records["dual"]["fixture"] == records["coordinate"]["fixture"]

    # For plain uniform zero padding the front can also precede padding,
    # provided the zero boundary preserves entire pairs. Show both prices.
    h = K//2
    plain = outer+rank*sum(leaf(h, h, h, False))
    shared = outer+rank*sum(leaf(h, h, h, True))
    free = n*n*lower(n, k//2)
    assert free == 7**5*(n//32)**2*(n//16-1)
    assert n//64 < k//2 <= n//32
    refs = dict(uniform_plain=plain, uniform_raw_front=shared+2*n*n,
                uniform_padded_front=shared+2*(b*K)**2,
                free_maps_min_contraction=int(free),
                standard_six=standard(n, 6), standard_seven=standard(n, 7))
    assert expected == records["dual"]["total"] < records["coordinate"]["total"]
    assert expected < min(plain, refs["uniform_raw_front"], free)
    return dict(n=n, base=b, terms=rank, k=k, K=K, groups=m,
                shifts=[j*min(m, d//3) for j in range(3)], outer_gates=L,
                min_contraction=k//2, references=refs, **records)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    register_check()
    print(json.dumps([verify(*case) for case in CASES], indent=2, sort_keys=True))
