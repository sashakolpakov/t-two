"""Exact real arithmetic certificate for the six-label construction vs Strassen.

No benchmark data, large tables or third-party modules are needed for the proof.
The 48-product extension uses the printed circuit verified by check_printed.py.
"""
from bisect import bisect_left
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import json

N = 8192
SLOTS = range(3)
LABELS = range(6)
CODES = tuple(product(range(2), repeat=3))
POINTS = (16, 168, 372, 312, 114, 18, 1)
ADDS = (0, 104, 364, 376, 146, 22, 1)
WEIGHTS = (16, 168, 344, 248, 68, 6, 0)


def omissions(code):
    x = tuple(code[s-1] ^ code[(s+1) % 3] for s in SLOTS)
    e = (-1)**sum(code)
    rows = []
    for s in SLOTS:
        u = (s+e) % 3
        rows.append((2*s+x[s], 2*u+1-x[u])[::e])
    return tuple(rows)


def verify_tensor():
    # A surviving triple assigns each label to precisely one omission.
    # Its signature lists the block read in each slot and the ordered
    # omissions in each row after a common relabeling. Pair by signature.
    edges = {c:omissions(c) for c in CODES}
    for s in SLOTS:
        own = {2*s, 2*s+1}
        assert {frozenset(edges[c][s]) for c in CODES} == {
            frozenset((a,b)) for a in own for b in set(LABELS)-own}
    mixed = {}
    diagonal = 0
    for triple in product(CODES, repeat=3):
        order = sum((edges[c][s] for s,c in enumerate(triple)), ())
        if sorted(order) != list(LABELS):
            continue
        sign = (-1)**sum((sum(c) % 2)*(c[0]^c[2]) for c in triple[:2])
        if len(set(triple)) == 1:
            assert sign == 1
            diagonal += 1
            continue
        blocks = tuple(c[:s]+c[s+1:] for s,c in enumerate(triple))
        signature = tuple(order.index(j) for c in triple for row in edges[c] for j in row)
        mixed.setdefault((blocks, signature), []).append(sign)
    assert diagonal == 8 and len(mixed) == 4
    assert all(sorted(signs) == [-1,1] for signs in mixed.values())

    # Classes 0,1,2 each exclude one slot. Class 3 has z=t-1 choices.
    # For a projected sum the missing coordinate is fixed once.
    r, w = [0]*7, [0]*7
    h = [[0]*7 for _ in SLOTS]
    for p in product(range(4), repeat=6):
        sizes = []
        for s in SLOTS:
            live = [edges[c][s] for c in CODES if all(
                p[j] != s or j in edges[c][s] for j in LABELS)]
            if not live:
                break
            sizes.append([sum(j in e for e in live) for j in (2*s, 2*s+1)])
        if len(sizes) != 3:
            continue
        i = p.count(3)
        r[i] += 1
        w[i] += int(0 in p)
        for s, (a,b) in enumerate(sizes):
            h[s][i] += int(a*b != 0)
            for bit,count in enumerate((a,b)):
                if p[2*s+bit] == 3 and count > 1:
                    h[s][i-1] += count-1
    assert tuple(r) == POINTS and tuple(w) == WEIGHTS
    assert all(tuple(row) == ADDS for row in h)


def cycle(t, k):
    """Return total bill and variable products. All three maps are charged."""
    r, h, odd = [sum(a*(t-1)**j for j,a in enumerate(row))
                 for row in (POINTS, ADDS, WEIGHTS)]
    q = 2*t*t
    forward = h + 4*(t-1 + t%2)*((t+1)**4-t**4)
    maps = 3*forward + r-q*q + (t%2)*odd
    return (maps + r*(2*k-1))*k*k, r*k**3


def box(x, y, z):
    """Shifted real cost T+xz and products, with standard 18-add splits."""
    direct = 2*x*y*z, x*y*z
    a,b,c = x//2, y//2, z//2
    if min(a,b,c) == 0:
        return direct
    inner, products = box(a,b,c)
    rem = x*y*z - 8*a*b*c
    return min(direct, (7*inner + 5*(a*b+b*c+c*a) + 2*rem, 7*products+rem))


def cost(n, s, core):
    total, products, t, k = core
    if s < n:
        d = n-s
        # Contracted axis is the middle dimension. Sum shifted costs once.
        for dims in ((d,n,n), (s,d,n), (s,s,d)):
            u, r = box(*dims)
            total += u
            products += r
        total -= n*n - s*s
    return total, products, s, t, k


def plans():
    cores = {}
    for t in range(20,49):
        for k in range(4,17):
            s = 2*t*t*k
            candidate = (*cycle(t,k), t,k)
            if s not in cores or candidate < cores[s]:
                cores[s] = candidate
    sizes = sorted(cores)
    for n in range(N, 4*(N-1)+1):
        i = bisect_left(sizes, n)
        assert 4 <= i <= len(sizes)-4
        yield n,min(cost(n,s,cores[s]) for s in sizes[i-4:i+4])


def shifted(n, c=6, b=2):
    """D for unit linear cost, variable product price b-1."""
    j = 0
    while b*n > 6*(c-1)*(1 << j):
        j += 1
    return Q(7**j*n*n*(b*n+(c-1)*(1 << j)), 8**j), j


def reference(n, c=6, b=2):
    d,j = shifted(n,c,b)
    return d-c*n*n, j


def order_8192():
    n = N
    bill,r = cycle(32,4)
    assert (bill,r) == (274883791728,97137107264)
    out = {}
    for c in (6,5,4):
        base,j = reference(n,c)
        assert j == 10 and n == 8*2**j
        assert base == 7**j*8**2*(16+c-1) - c*n*n
        out[str(3*c)] = dict(reference=int(base), depth=j, products=7**j*8**3,
                             saving_bp=int(10000*(1-bill/base)))
    linear = bill-r
    assert 100*linear <= 76*(out["18"]["reference"]-out["18"]["products"])
    assert 100*r <= 76*out["18"]["products"]
    # An affine inequality against each fixed tree holds on the whole
    # interval if true at its endpoints, even if the best depth changes.
    weighted = []
    for price in (Q(1,2), Q(8)):
        base,j = reference(n,6,1+price)
        new = linear+price*r
        assert 10000*new <= 7565*base
        weighted.append(dict(price=str(price), depth=j, reference=int(base),
                             cycle=int(new), saving_bp=int(10000*(1-new/base))))

    # Same side-eight leaves. Precompute two sums for each of the three
    # binary maps on the two inputs and output test before grid expansion.
    points = cycle(16,1)[1]
    dense16 = cycle(16,16)[0]
    grid_maps = dense16 - points*16**2*31
    s8 = grid_maps + 6*(n//2)**2 + points*8**2*(12+7*15)
    assert s8 == 276730476096
    return dict(references=out, cycle_4=dict(total=bill, products=r),
                cycle_8=dict(total=s8, products=points*7*8**3,
                             leaves=points*7, grid_maps=grid_maps),
                price_endpoints=weighted)


def check_binary():
    # The output test is row major, pairing directly with entries of AB.
    # Two sums in each slot precede expansion, then three per slot.
    def maps(x):
        a,b,c,d = x
        u,v = c+d,a+b
        h = a+d
        left = (h,u,a,d,v,u-h,v-h)
        u,v = a+b,c+d
        h = a+d
        right = (h,a,u-h,v-h,d,u,v)
        u,v = a+c,b+d
        h = a+d
        test = (h,u-h,v,u,v-h,d,a)
        return left,right,test
    mats = [maps([int(i==j) for i in range(4)]) for j in range(4)]
    for i,j,k in product(range(4),repeat=3):
        actual = sum(a*b*c for a,b,c in zip(mats[i][0],mats[j][1],mats[k][2]))
        assert actual == int(i%2 == j//2 and k == (i//2)*2 + j%2)


def proof():
    verify_tensor()
    check_binary()
    limits = {6:(2417,2400), 5:(2041,2022), 4:(1627,1605)}
    maxima = {c:[(Q(0),0), (Q(0),0)] for c in limits}
    digest = sha256()
    rows = {}
    count = 0
    for n,(u, r, s, t, k) in plans():
        assert 0 < r < u and s == 2*t*t*k
        count += 1
        digest.update(f"{n},{u},{r},{s},{t},{k}\n".encode("ascii"))
        if n in (8192,8218,8255,11913,12288,16384,32764):
            rows[n] = dict(total=u, products=r, core=s, t=t, k=k)
        for c, (saving,shift) in limits.items():
            h,_ = reference(n,c)
            d,_ = shifted(n-1,c)
            assert 10000*u <= (10000-saving)*h, (n,c)
            assert 10000*(16*u+205*n*n) <= 16*(10000-shift)*d, (n,c)
            maxima[c][0] = max(maxima[c][0], (u/h,n))
            maxima[c][1] = max(maxima[c][1], (Q(16*u+205*n*n,16)/d,n))
    assert count == 24573 and 205*(48-16) == 410*16
    for c,(saving,shift) in limits.items():
        # The rounded shifted bound contracts far enough after one level.
        assert (10000-shift)*48 <= (10000-saving)*49
        assert [int(10000*(1-x)) for x,n in maxima[c]] == [saving,shift]
        assert all(n == 8255 for x,n in maxima[c])
    return dict(orders=count, first=N, last=4*(N-1), plans_sha256=digest.hexdigest(),
                examples=rows, at_8192=order_8192(), worst={
                    3*c:[dict(order=n,ratio=str(x),saving_bp=int(10000*(1-x)))
                         for x,n in maxima[c]] for c in limits})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    print(json.dumps(proof(), sort_keys=True, indent=2))
