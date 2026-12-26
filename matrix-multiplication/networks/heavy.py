"""Three heavy exceptional coordinates for the six-label cycle.

See the report() function for the scalar circuit charges. Use
python3 -B -S networks/heavy.py > networks/heavy.json
in matrix-multiplication. No external modules or large matrices.

Set z=t-1. Give the three exceptional values weights (-m,-m,m),
and let z ordinary values have weights ±1 summing to m. Here 1<=m<=z
and m has the parity of z. The original dual columns and cancellation
proof still work. The test Z uses D on all four axes. Two bounds hold
uniformly over this family as t grows.

1. The worst absolute path envelope E is Theta(t^5 / m^3).

For output ij, E_ij sums over all paths from A and B coefficients
through the grid to that output, taking the absolute value before
cancellation. It bounds the per-entry error by epsilon E_ij on inputs
bounded by 1 if all path coefficients change by at most epsilon in
relative terms. It is not a condition number or a prediction of FP32
error. Each code triple's sum factors over the six physical labels.

For one physical label record the omission slots (a,b,c) of the three
selected codes. Each input row has absolute mass <=1 except at a
pivot, which costs 1+z/m for P and t/m for D. When c != 2 the test
column has weighted absolute mass 2 and vanishes at 2. A surviving
input pivot can then occur only at 1 with B omitted or at 0 with A
omitted. Thus the bound costs a factor t/m when (a,b)=(2,1) or (0,2),
and a constant otherwise. When c=2, the sum over ordinary values costs
z and each exception costs O(t) unless A and B both pivot at 2.
This requires (a,b)=(1,0), costing an extra factor t/m. The finite
histogram in unit_exponents gives at most three factors t/m in addition
to the base t^2 of the two omitted labels. There are only 128 code
triples reading the fixed test block. Conversely the integer triple
(0,7,1), printed in (j,i,h) order as (000,111,100), with test digits
(0,0,1,0) gives factors at least 1,t/m,2t,t/m,1,t^2/m in label order.
This also covers any unit signs at m=1. Taking m=z gives E=Theta(t^2),
matching the lower bound 2t^2 from all-ones inputs up to a constant.

2. For isotropic independent relative noise on point products the
RMS amplification factor is Theta(t/m^2+m^2/t). See order_proof below.
"""
from collections import Counter
from functools import cache
from itertools import product
from math import lcm, prod, sqrt
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cycle_eight import AXES, CODES, OMIT, ORDER, SLOTS, block
from cycle_alias import addresses, sign as alias_sign, check_structure
from cycle_eight import sign as gpu_sign
from cycle_prune import PASSES
from cycle_weights import cost, aliases
from gauge_search import terms, dual


def heavy(t):
    z = t-1
    return (-z,-z,z)+(1,)*z


def medium(t,m):
    z = t-1
    if not 0 < m <= z or (z-m)%2:
        raise ValueError("need a positive m of the same parity as t-1 and at most t-1")
    return (-m,-m,m)+(1,)*((z+m)//2)+(-1,)*((z-m)//2)


def original(t):
    return ((-t-1,)+(1,)*(t+1) if t%2 else (1,-1)*((t+2)//2))


def columns(w,s,h):
    """Normalized columns scaled by their common denominator."""
    m = lcm(*w[:3])
    p = 3-s-h
    for v in (h,*range(3,len(w))):
        col = [0]*len(w)
        if dual(s,h):
            col[v], col[p] = m//w[v], -m//w[p]
        else:
            col[v], col[p] = m, -m*w[v]//w[p]
        assert sum(r*x for r,x in zip(w,col)) == 0
        yield col


def unit_exponents():
    histogram = Counter()
    for codes in product(CODES,repeat=3):
        degree = 0
        for j in range(6):
            a,b,c = (next(h for h in SLOTS if j in OMIT[q][h]) for q in codes)
            degree += (1+((a,b)==(1,0)) if c == 2 else (a,b) in ((2,1),(0,2)))
        histogram[degree] += 1
    assert histogram == {2:176,3:200,4:96,5:40}
    return histogram


def envelope(w):
    """Exact worst-path envelope. Only the final division uses decimals."""
    t,m = len(w)-2,lcm(*w[:3])
    rows = {}
    for s,h in product(SLOTS,repeat=2):
        if s == h:
            rows[s,h,0] = rows[s,h,1] = [m]*len(w)
        elif s == 2:
            c = list(columns(w,s,h))
            rows[s,h,0],rows[s,h,1] = [list(map(abs,x)) for x in c[:2]]
        else:
            rows[s,h,0] = [sum(map(abs,x)) for x in zip(*columns(w,s,h))]
    coeff = {(a,b,c,d): sum(abs(u)*x*y*v for u,x,y,v in
             zip(w,rows[0,a,0],rows[1,b,0],rows[2,c,d]))
             for a,b,c,d in product(SLOTS,SLOTS,SLOTS,range(2))}
    maximum = max(sum(n*prod(coeff[f] for f in factors)
                      for factors,n in triples.items()) for triples in terms().values())
    if all(abs(x)==m for x in w[:3]):
        bits = dict(zip(AXES[1][2],(0,0,1,0)))
        for j,lower in enumerate((m,t,2*t*m,t,m,t*t)):
            hs = tuple(next(h for h in SLOTS if j in OMIT[q][h]) for q in (0,7,1))
            assert coeff[hs+(bits.get(j,0),)] >= lower*m**2
        assert maximum >= 2*t**5*m**15
    return maximum/m**18


@cache
def patterns():
    """A symbol 3 names any ordinary digit. Keep an independent choice per label."""
    result = []
    for pt in product(range(4),repeat=6):
        active = tuple(tuple(c for c in CODES if all(pt[j]!=s for j in AXES[c][s]))
                       for s in SLOTS)
        if all(active):
            result.append((pt,active))
    return result


@cache
def multiplicity(edges,odd):
    """Ordinary-to-ordinary Gram entries identify two digit choices.

    A pivot paired with an ordinary point y contributes a factor w_y.
    The parity of these occurrences in a connected component determines
    whether its sum is t-1 or the signed sum of the ordinary weights.
    """
    groups = []
    for i,j in edges:
        for k in range(len(groups)-1,-1,-1):
            if groups[k] & ((1<<i)|(1<<j)):
                i_mask = groups.pop(k)
                break
        else:
            i_mask = 0
        mask = (1<<i)|(1<<j)|i_mask
        for k in range(len(groups)-1,-1,-1):
            if groups[k] & mask:
                mask |= groups.pop(k)
        groups.append(mask)
    merged = sum(g.bit_count()-1 for g in groups)
    odd_count = odd.bit_count()
    for g in groups:
        count = (g&odd).bit_count()
        odd_count -= count-count%2
    return merged,odd_count


def term_energy(w, sign=gpu_sign, *, exact=False):
    """Sum_p w_p^2 ||A_p||_F^2 ||B_p||_F^2 ||Z_p||_F^2 on aggregated rows.

    The two appearances of a block may interfere. Their inner product
    factors into four local Gram entries. A pair of ordinary positions
    must select equal digits. An ordinary-to-pivot inner product depends
    linearly on that digit's sign. Sum over connected components exactly.
    """
    z,m = len(w)-3,lcm(*w[:3])
    local = {}
    for s,h in product(SLOTS,repeat=2):
        if s == h:
            continue
        rows = list(zip(*columns(w,s,h)))
        for u,v in product(range(4), repeat=2):
            a = sum(x*y for x,y in zip(rows[u],rows[v]))
            if (u==3) != (v==3):
                a *= w[3]
            local[s,h,u,v] = a
    total = 0
    for pt,active in patterns():
        sums = []
        for s in SLOTS:
            grouped = Counter()
            for c in active[s]:
                for d in (c,c^(1<<s)):
                    if d<c or d not in active[s]:
                        continue
                    a = 1 if c==d else 2*sign(c,s)*sign(d,s)
                    edges,odd = [],0
                    for i,(j,k) in enumerate(zip(AXES[c][s],AXES[d][s])):
                        u,v = pt[j],pt[k]
                        a *= local[s,ORDER[s][i//2],u,v]
                        if not a:
                            break
                        if u==v==3 and j!=k:
                            edges.append((min(j,k),max(j,k)))
                        elif (u==3) != (v==3):
                            odd ^= 1<<(j if u==3 else k)
                    if a:
                        grouped[tuple(edges),odd] += a
            sums.append([(e,o,v) for (e,o),v in grouped.items() if v])
        count = pt.count(3)
        subtotal = 0
        for (e,o,a),(f,p,b),(g,q,c) in product(*sums):
            merged,n = multiplicity(e+f+g,o^p^q)
            subtotal += a*b*c*z**(count-merged-n)*sum(w[3:])**n
        assert subtotal >= 0
        total += subtotal*prod(w[x] for x in pt)**2
    if exact:
        from fractions import Fraction
        return Fraction(total,m**24)
    return total/m**24


def rms_exponents():
    """Number of simultaneous input pivots, with the third slot omitted."""
    histogram = Counter()
    for codes in product(CODES,repeat=3):
        n = 0
        for j in range(6):
            a,b,c = (next(h for h in SLOTS if j in OMIT[q][h]) for q in codes)
            n += (a,b,c) in ((0,2,1),(2,1,0),(1,0,2))
        histogram[n] += 1
    assert histogram == {0:296,1:144,2:72}
    for s,c in enumerate((0,3,4)):
        a,b = AXES[c][s], AXES[c^(1<<s)][s]
        if s < 2:
            assert a[s+1] != b[s+1] and not {a[s+1],b[s+1]} & {0,2}
        else:
            assert 2 in b
        pivots = sum(j in (0,2) and j == 3-s-ORDER[s][i//2] for i,j in enumerate(a))
        assert pivots == (1,2,1)[s]
    for s,c in enumerate((0,2,0)):
        a,b = AXES[c][s],AXES[c^(1<<s)][s]
        if s==0:
            assert a[1]!=b[1] and not {a[1],b[1]} & {1,4}
        if s==1:
            assert a[0] not in (1,4) and b[0] in (1,4) and ORDER[s][0]==2
        if s==2:
            assert 1 in b and not {1,4} & set(a)
        else:
            assert set(a[2:])=={1,4} and ORDER[s][1]==(2,0)[s]
    return histogram


def order_proof():
    """Let S=sum_p w_p^2 ||A_p||^2 ||B_p||^2 ||Z_p||^2.

    Norms apply to the fully assembled coefficient rows at point p.
    For independent, centered, unit-variance entries in both inputs
    and independent centered relative noise of variance v at each
    point product, expected squared Frobenius error is v*S. The
    expected squared norm of the exact answer is q^3 for q=2t^2.
    The reported RMS factor sqrt(S/q^3) is a ratio of second moments.
    It does not model correlated input/output roundoff.

    The squared norm of any input row is at most 1 except on a
    pivot, where it is 1+z/m^2 or t/m^2. Each block appears twice,
    so ||sum_c X_c||^2 <= 2 sum_c ||X_c||^2. Expanding the three
    sums gives at most 512 products of six local weighted sums.

    For m^2<=t each weighted sum costs O(t) unless two slots pivot
    simultaneously. Then the third must omit the label and the cost
    is O(t^2/m^2). The histogram gives at most two such labels, hence
    S=O(t^8/m^4). For m^2>=t all input rows have bounded norm and
    each Z-active label has sum_y w_y^2 ||D(y,:)||^2=2t. A Z-omitted
    label gives 3m^2+z. This gives S=O(t^4 m^4).

    Both lower bounds are independent of signs. Choose four distinct
    ordinary symbols a,b,c,d. At points (0,a,2,b,c,d) the selected
    leaves of integer codes (0,3,4) have four pivots of squared norm
    >= t/m^2 between them. The partners reading the same blocks are
    orthogonal on axes 1 and 2 in A and B. In Z the partner vanishes
    on label 2. Thus S >= z(z-1)(z-2)(z-3) m^4 (t/m^2)^4.

    At points (a,2,b,c,2,d), choose codes (0,2,0). A uses P copies
    and B uses P pivots on labels 4 and 1. Z omits them. Each squared
    norm is >=1.
    In A the companion is orthogonal on axis 1. In B the companion
    uses the exceptional copy on axis 0 where our selected term uses
    an ordinary copy. The Z companion vanishes on label 1. Thus
    S >= z(z-1)(z-2)(z-3) m^4. It follows that the RMS factor stays
    bounded if and only if m=Theta(sqrt(t)) within this family.
    """


def dense_energy(w):
    """Independent literal check on actual physical points for both sign rules."""
    m = lcm(*w[:3])
    side = len(w)
    norm = {}
    for s,h in product(SLOTS,repeat=2):
        if s != h:
            vectors = list(zip(*columns(w,s,h)))
            norm[s,h] = [[sum(x*y for x,y in zip(a,b)) for b in vectors] for a in vectors]
    data = []
    for s in SLOTS:
        terms_s = []
        for a in CODES:
            for b in (a,a^(1<<s)):
                if b < a:
                    continue
                coeff = tuple((1 if a==b else 2*f(a,s)*f(b,s)) for f in (gpu_sign,alias_sign))
                factors = tuple((j,k,norm[s,ORDER[s][i//2]])
                                for i,(j,k) in enumerate(zip(AXES[a][s],AXES[b][s])))
                terms_s.append((a,b,coeff,factors))
        data.append(terms_s)
    total_gpu = total_alias = 0
    for pt,active in patterns():
        fixed = []
        for s in SLOTS:
            slot = []
            for a,b,(u,v),factors in data[s]:
                if a not in active[s] or b not in active[s]:
                    continue
                variable = []
                for j,k,table in factors:
                    if pt[j]==pt[k]==3 and j==k or (pt[j]!=3 and pt[k]!=3):
                        h = table[pt[j]][pt[k]]
                        u,v = u*h,v*h
                    else:
                        variable.append((j,k,table))
                if u:
                    slot.append((u,v,variable))
            fixed.append(slot)
        x = list(pt)
        indices = [i for i,b in enumerate(pt) if b==3]
        weight = prod(w[y] for y in pt)**2
        for ordinary in product(range(3,side),repeat=len(indices)):
            for i,y in zip(indices,ordinary):
                x[i] = y
            gpu = alias = weight
            for slot in fixed:
                p = q = 0
                for u,v,factors in slot:
                    mult = 1
                    for j,k,table in factors:
                        mult *= table[x[j]][x[k]]
                    p += u*mult
                    q += v*mult
                gpu *= p
                alias *= q
            total_gpu += gpu
            total_alias += alias
    return total_gpu/m**24,total_alias/m**24


def route(pt,s,main=2,other=1):
    return sum(x<3 for j,x in enumerate(pt)
               if s == (main if j//2 != main else other))


def power(s,addr):
    return sum(x<3 and dual(s,ORDER[s][i//2]) for i,x in enumerate(addr))


@cache
def charges(main=2,other=1):
    """All special weights outside group main go to main, the rest to other.

    Both flags are independent of their entire own group. Their sum is
    the total number of exceptional coordinates. Strip the denominator
    from D rows and charge each required nonzero power of m on a block
    wire once. P pivot sums cost one scale of the ordinary subtotal.
    An alias between two projected addresses survives precisely when
    the two flags agree. The old addition pruning and transpose stay.
    """
    seen = {(s,block(c,s)): {} for s in SLOTS for c in CODES}
    for pt,active in patterns():
        flags = tuple(route(pt,s,main,other) for s in SLOTS)
        assert sum(flags) == 6-pt.count(3)
        for s in SLOTS:
            for c in active[s]:
                addr = tuple(pt[j] for j in AXES[c][s])
                exponent = flags[s]-power(s,addr)
                seen[s,block(c,s)].setdefault(addr,set()).add(exponent)
    result = []
    for s in SLOTS:
        poly = [0]*5
        for (slot,_),reads in seen.items():
            if slot != s:
                continue
            for addr,powers in reads.items():
                poly[addr.count(3)] += len(powers-{0})
            needed = set(reads)
            for axis in reversed(PASSES[s]):
                h = ORDER[s][axis//2]
                pivot = 3-s-h
                prev = set()
                for addr in needed:
                    if addr[axis] == pivot:
                        if not dual(s,h):
                            poly[addr.count(3)] += 1
                        for digit in (3,h):
                            prev.add(addr[:axis]+(digit,)+addr[axis+1:])
                    else:
                        prev.add(addr)
                needed = prev
        for bit,k,l in product(range(2),range(4),range(4)):
            if s in (k,l) or k==l<3:
                continue
            p,q = addresses(s,bit,3,3,3,k,l)
            if route(p,s,main,other) != route(q,s,main,other):
                poly[2+(k==3)+(l==3)] += 1
        result.append(poly)
    return result


def triplet(t):
    """Four weight families shared with six_gpu.py."""
    z = t-1
    m = min(range(1+t%2,t,2),key=lambda i:abs(i-sqrt(z)))
    yield 'positive',(-t-1,)+(1,)*(t+1)
    if t%2:
        yield 'dyadic',(-2,1,1)+(1,)*(z//2)+(-1,)*(z//2)
    else:
        yield 'unit',original(t)
    yield 'heavy',heavy(t)
    yield 'root',medium(t,m)


def pairings(w):
    m = lcm(*w[:3])
    assert sum(w)==0 and min(map(abs,w))>0
    for h in SLOTS:
        x,y = [list(columns(w,s,h)) for s in SLOTS if s!=h]
        for i,a in enumerate(x):
            for j,b in enumerate(y):
                assert sum(u*v*r for u,v,r in zip(a,b,w)) == m*m*(i==j)
        for col in columns(w,2,h) if h!=2 else ():
            assert sum((a*r)**2 for a,r in zip(col,w)) == 2*m*m


def circuit(t,k):
    """Side 2*t^2*k, uncut cycle, classical k-by-k point products, alias signs."""
    q,r,*baseline = cost(t)
    z=t-1
    no_scales = list(baseline)
    if t%2:
        a,b,c = aliases(t,0,0)
        copies,scales = 4*(t+1)**4,4*((t+1)**4-t**4)
        no_scales = [u-v for u,v in zip(baseline,(copies,copies+scales+a-b,scales))]
    extra = [sum(v*z**j for j,v in enumerate(poly)) for poly in charges()]
    assert sum(extra)==28+300*z+344*z*z+120*z**3+8*z**4
    def price(total):
        return (total+(2*k-1)*r)*k*k
    return dict(order=q*k,k=k,products=r*k**3,original_cost=price(sum(baseline)),
                cost_m_above_one=price(sum(no_scales)+sum(extra)),scales_and_lost_aliases=extra)


def stats(t,k):
    results = {}
    for kind,w in triplet(t):
        pairings(w)
        v_gpu,v_alias = [term_energy(w,f) for f in (gpu_sign,alias_sign)]
        if t<=4:
            assert dense_energy(w)==(v_gpu,v_alias)
        if kind in ("unit","heavy","root"):
            z,m = t-1,abs(w[0])
            lower = z*(z-1)*(z-2)*(z-3)*m**4*max(1,(t/m**2)**4)
            assert min(v_gpu,v_alias)>=lower
        results[kind] = dict(w_first=w[:3],worst=envelope(w),
                             gpu_rms=sqrt(v_gpu/(2*t*t)**3),
                             alias_rms=sqrt(v_alias/(2*t*t)**3))
    return dict(t=t,scores=results,arithmetic=circuit(t,k))


def report():
    check_structure()
    return dict(units="Exact real operations for uncut cycle with aliased signs. "
                      "RMS factors refer to independent point-product perturbations.",
                unit_degrees=unit_exponents(),unit_double_pivots=rms_exponents(),
                extra_coefficients=charges(),
                results=[stats(t,k) for t,k in ((3,1),(4,1),(5,1),(6,1),(7,1),(8,8),
                                                  (13,5),(16,8),(23,8),(24,8),(29,5),(32,8))])


if __name__ == '__main__':
    if sys.argv[1:]==['--dense']:
        for t in range(3,9):
            for kind,w in triplet(t):
                assert dense_energy(w)==(term_energy(w),term_energy(w,alias_sign))
                print('Passed both sign rules at',t,kind,flush=True)
    else:
        print(json.dumps(report(),indent=2))
