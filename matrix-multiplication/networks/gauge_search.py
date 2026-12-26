"""Odd six-label cycle. Route the second weight through the test slot.

Run python3 -B -S networks/gauge_search.py from matrix-multiplication.
The JSON on stdout prices uncut square cycles in the units of
cycle_weights.py. It also gives an absolute coefficient bound for the
trilinear expansion and exact small integer tests. No timings are taken.

Take w=(-m,1,1,±1,...) with even 2 <= m <= t+1 and total zero. On a
pair (P,D), the two digit columns at v outside their slots are
P=e_v-w_v/w_D e_D, D=e_v/w_v-e_P/w_P. Keep A=P whenever A is active,
Z=D whenever Z is active and the complementary column for B. A has
unit entries. B needs a nonunit scale only at its sum, at most one per
required fibre. Z's physical output at y is a signed copy or a signed
sum divided by w_y. Thus four axes yield a signed-sum table divided by
the four active weights. If k of these equal -m, route the existing flag
f=[0 occurs in group A] through Z, leaving exponent f-k on the table. The
other flag [0 outside group A] goes to A. Each retained point has at
most one zero inside and one outside group A since both must lie in
an A omission edge. For k=0 the exponent is 0 or 1, for k=1 it is -1
or 0, and for k=2 it is -1. The exponent zero uses the table directly.
At any address k is fixed, so one nonunit copy per wire suffices.

This removes Z's fibre scales. We count only requested nonunit copies
and B sum fibres. The existing restricted alias count for B now applies
to Z. The two occurrences read the same wires with the same flags. Signs
on ordinary weights may be folded into each full point product at no
arithmetic cost. This script keeps the existing point, star, alias,
pruned addition and transpose counts. It does not claim optimality.
"""
from functools import cache
from itertools import product
import json
from math import prod
from pathlib import Path
from random import Random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cycle_eight import AXES, CODES, ORDER, SLOTS, block
from cycle_alias import sign, check_structure, addresses
from cycle_prune import coefficients
from cycle_weights import aliases, cost
from paired_six import along


def weights(t, m):
    if t < 3 or not t % 2 or m % 2 or not 2 <= m <= t+1:
        raise ValueError("choose odd t and even m in [2,t+1]")
    n = (t+m-3)//2
    w = (-m, 1, 1)+(1,)*n+(-1,)*(t-1-n)
    assert len(w) == t+2 and not sum(w)
    return w


def dual(s, h):
    """Slot s active and slot h omitted. The other active slot is 3-s-h."""
    return s > 3-s-h


def columns(w, s, h):
    """Normalized one-axis columns times m, formed with integers."""
    m = -w[0]
    p = 3-s-h
    for v in (h, *range(3, len(w))):
        a = [0]*len(w)
        if dual(s, h):
            a[v], a[p] = m//w[v], -m//w[p]
        else:
            a[v], a[p] = m, -m*w[v]//w[p]
        assert sum(i*j for i,j in zip(a,w)) == 0
        yield a


def check_pairings(t,m):
    w = weights(t,m)
    for h in SLOTS:
        a,b = [list(columns(w,s,h)) for s in SLOTS if s != h]
        for i,x in enumerate(a):
            for j,y in enumerate(b):
                assert sum(r*v*u for r,v,u in zip(w,x,y)) == m*m*(i == j)


def scaled(pt,s):
    return (0 in pt[2:] if s == 0 else
            0 in pt[:2] if s == 2 else False)


def check_aliases():
    check_structure()
    for s,bit in product(SLOTS,range(2)):
        for k,l in product(range(4),repeat=2):
            if s in (k,l) or k == l < 3 or (s == 2 and 0 in (k,l)):
                continue
            p,q = addresses(s,bit,3,3,3,k,l)
            assert scaled(p,s) == scaled(q,s)


def net_power(s, addr, flag):
    return int(flag)-(addr.count(0) if s == 2 else 0)


@cache
def pattern_counts():
    """Symbols 0,1,2 and a freely chosen ordinary symbol on every axis."""
    seen = {(s,block(c,s)): {} for s in SLOTS for c in CODES}
    for pt in product(range(4),repeat=6):
        live = [[c for c in CODES if all(pt[j] != s for j in AXES[c][s])]
                for s in SLOTS]
        if not all(live):
            continue
        assert sum(scaled(pt,s) for s in SLOTS) == pt.count(0)
        for s in SLOTS:
            for c in live[s]:
                addr = tuple(pt[j] for j in AXES[c][s])
                power = net_power(s,addr,scaled(pt,s))
                assert -1 <= power <= 1
                seen[s,block(c,s)].setdefault(addr,set()).add(power)
    counts = []
    for s in SLOTS:
        copies, sums = [0]*5, [0]*4
        for (slot,_), reads in seen.items():
            if slot != s:
                continue
            for addr, powers in reads.items():
                assert len(powers-{0}) <= 1
                if powers-{0}:
                    copies[addr.count(3)] += 1
            for i,n in enumerate(coefficients(s,set(reads))):
                sums[i] += n
        assert sums == [8,80,68,16]
        counts.append((copies,sums))
    return counts


def maps(t):
    if t < 3 or not t % 2:
        raise ValueError("expected an odd length of at least three")
    q,r,*baseline = cost(t)
    old = [4*(t+1)**4, 4*(t+1)**4+4*((t+1)**4-t**4), 4*((t+1)**4-t**4)]
    current = []
    for s,(copies,sums) in enumerate(pattern_counts()):
        poly = sums if s == 1 else copies
        current.append(sum(x*(t-1)**i for i,x in enumerate(poly)))
    a,b,z = aliases(t,0,0)
    new = [v-x+y+o-u for v,x,y,o,u in zip(baseline,old,current,(a,b,z),(a,z,b))]
    return dict(t=t, side=q, points=r, old_maps=baseline, maps=new,
                old_scales=old, scales=current, saved=sum(old)-sum(current))


def fixture(t,m):
    """Compare a literal contraction and each routed wire to the direct sections."""
    w = weights(t,m)
    n, side = 2*t*t, t+2
    rng = Random(7111+t)
    matrices = [[rng.randrange(-5,6) for _ in range(n*n)] for s in SLOTS]
    A,B,Z = matrices
    target = sum(A[i*n+h]*B[h*n+j]*Z[i*n+j]
                 for i,h,j in product(range(n),repeat=3))
    banks = {}
    for s,c in product(SLOTS,CODES):
        if c != block(c,s):
            continue
        r,d = [c>>a&1 for a in ORDER[s]]
        wire = [matrices[s][(r*t*t+i)*n+d*t*t+j] for i,j in product(range(t*t),repeat=2)]
        norm = wire
        shape, full = [t]*4, [t]*4
        for a in range(4):
            h = ORDER[s][a//2]
            mat = list(zip(*columns(w,s,h)))
            norm = along(norm,a,mat,full)
            if s == 2:
                mat = [[v*w[y]//m for v in row] for y,row in enumerate(mat)]
                assert all(abs(v)<=1 for row in mat for v in row)
            wire = along(wire,a,mat,shape)
        banks[s,c] = wire,norm
    total = 0
    for pt in product(range(side),repeat=6):
        live = [[c for c in CODES if all(pt[j] != s for j in AXES[c][s])] for s in SLOTS]
        if not all(live):
            continue
        factors = []
        for s in SLOTS:
            value = 0
            flag = scaled(pt,s)
            for c in live[s]:
                addr = tuple(pt[j] for j in AXES[c][s])
                idx = 0
                for y in addr:
                    idx = idx*side+y
                wire,norm = banks[s,block(c,s)]
                if s == 2:
                    units = prod(w[y] for y in addr if y)
                    exponent = net_power(s,addr,flag)
                    routed = wire[idx]*units*(-m)**(4+exponent)
                else:
                    routed = wire[idx]*(-m)**int(flag)
                assert routed == norm[idx]*(-m)**int(flag)
                value += sign(c,s)*routed
            factors.append(value)
        total += prod(factors)*prod(w[y] for y in pt if y)
    assert total == target*m**12
    return dict(t=t,m=m,side=n,value=target)


@cache
def terms():
    """Group by test output block and whether each digit is ordinary or exceptional."""
    from collections import Counter
    from cycle_eight import OMIT
    which = {c:tuple(next(h for h in SLOTS if j in OMIT[c][h]) for j in range(6))
             for c in CODES}
    result = {(b,d):Counter() for b in range(4) for d in product((0,1),repeat=4)}
    for a,b,c in product(CODES,repeat=3):
        for bits in product((0,1),repeat=4):
            d = dict(zip(AXES[c][2],bits))
            factors = tuple(sorted((which[a][j],which[b][j],which[c][j],d.get(j,0))
                                  for j in range(6)))
            result[block(c,2),bits][factors] += 1
    return result


def bound(t,m):
    """Absolute path sum E before all cancellation, at the most exposed scalar output.

    For output ij, sum |weight| |A coefficient| |B coefficient|
    |Z_ij coefficient| over points, code triples and all A,B entries.
    E bounds absolute error per entry for unit max-entry inputs when
    every path coefficient receives a relative perturbation <= 1.
    Equivalently epsilon E bounds the error at perturbation epsilon.
    This is a worst-case coefficient envelope, not a floating-point error measurement.
    """
    w = weights(t,m)
    local = {}
    for s,h in product(SLOTS,repeat=2):
        if s == h:
            local[s,h,0] = local[s,h,1] = [m]*len(w)
        elif s == 2:
            mat = list(columns(w,s,h))
            local[s,h,0],local[s,h,1] = [list(map(abs,col)) for col in mat[:2]]
        else:
            local[s,h,0] = [sum(map(abs,row)) for row in zip(*columns(w,s,h))]
    coeff = {}
    for a,b,c,d in product(SLOTS,SLOTS,SLOTS,range(2)):
        coeff[a,b,c,d] = sum(abs(u)*x*y*z for u,x,y,z in
                            zip(w,local[0,a,0],local[1,b,0],local[2,c,d]))
    table = {key:sum(n*prod(coeff[f] for f in factors)
                     for factors,n in triples.items())
             for key,triples in terms().items()}
    denom = m**18
    worst = max(table.values())
    mean = sum(val*(t-1)**sum(d) for (_,d),val in table.items())/(4*t**4*denom)
    return dict(m=m,worst=worst/denom,mean=mean)


def check_bound(t,m):
    """Independent pointwise computation of all absolute output envelopes at small t."""
    w = weights(t,m)
    side = t+2
    tables = {}
    for s in (0,1):
        x = [1]*t**4
        dims = [t]*4
        for axis in range(4):
            h = ORDER[s][axis//2]
            mat = [list(map(abs,row)) for row in zip(*columns(w,s,h))]
            x = along(x,axis,mat,dims)
        tables[s] = x
    answer = [[0]*side**4 for _ in range(4)]
    for pt in product(range(side),repeat=6):
        def index(c,s):
            i = 0
            for j in AXES[c][s]:
                i = i*side+pt[j]
            return i
        factor = abs(prod(w[y] for y in pt))
        for s in (0,1):
            factor *= sum(tables[s][index(c,s)] for c in CODES)
        for c in CODES:
            answer[block(c,2)][index(c,2)] += factor
    output = []
    for x in answer:
        dims = [side]*4
        for axis in range(4):
            h = ORDER[2][axis//2]
            mat = [list(map(abs,row)) for row in columns(w,2,h)]
            x = along(x,axis,mat,dims)
        output.extend(x)
    expected = bound(t,m)
    assert max(output)/m**12 == expected["worst"]
    assert sum(output)/(len(output)*m**12) == expected["mean"]


def report(t,k):
    data = maps(t)
    old = (sum(data['old_maps'])+data['points']*(2*k-1))*k*k
    new = (sum(data['maps'])+data['points']*(2*k-1))*k*k
    z = t-1
    assert old-new == data['saved']*k*k == (224+248*z+96*z*z+16*z**3)*k*k
    data.update(point_side=k,order=k*data['side'],old_cost=old,cost=new)
    scores = [bound(t,m) for m in range(2,t+2,2)]
    dyadic = [v for v in scores if v['m'].bit_count()==1]
    data.update(old_bound=scores[-1],best_bound=min(scores,key=lambda x:x['worst']),
                dyadic_bound=min(dyadic,key=lambda x:x['worst']))
    for key in ('old_bound','best_bound','dyadic_bound'):
        check_pairings(t,data[key]['m'])
    return data


if __name__ == '__main__':
    check_aliases()
    checks = []
    for t,m in ((3,2),(3,4),(5,4)):
        check_pairings(t,m)
        check_bound(t,m)
        checks.append(fixture(t,m))
    results = [report(t,k) for t,k in ((3,1),(5,1),(9,8),(13,5),(17,8),(23,8),(29,5),(33,8))]
    print(json.dumps(dict(reference="cycle_weights.cost(t), uncut, classical points",
                          checks=checks, scales_z_ascending=[
                              (sums if s == 1 else copies)
                              for s,(copies,sums) in enumerate(pattern_counts())],
                          results=results),indent=2))
