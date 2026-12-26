"""Exact checks for the uncut three-heavy-weight circuit in heavy.py.

Run python3 -B -S networks/routed.py > networks/routed.json from
matrix-multiplication. The circuit uses cycle_alias.sign and routes all
nonunit weights on groups 0 and 1 through Z, and on group 2 through B.
Ordinary signs are applied at full points. All comparisons use integers.

The checker proves each live leaf wire coefficientwise by comparing its
four local vectors with the normalized sections, including the power of
m left after routing. Every reused pair has the same two block addresses
and powers in both orientations. At a projected address each star's
omitted coordinate is filled with an ordinary value. We check all
completions, including that this cannot change its exponent. The small
dense products then exercise the actual stars, point signs, alias table
and transposed test map and compare every output to classical products.
These fixtures supplement the coefficient identities and are not a
claim of enumerating all n^6 coefficients of the assembled algorithm.
"""
from itertools import product
import json
from math import prod
from random import Random

import heavy
from cycle_alias import addresses, check_structure, sign
from cycle_eight import ADDS, AXES, CODES, OMIT, ORDER, SLOTS, block, orientation
from cycle_prune import PASSES
from cycle_weights import cost
from gauge_search import maps
from paired_six import along


def guard():
    for t in (1,2,4,16):
        try:
            maps(t)
        except ValueError:
            continue
        raise AssertionError("odd-only pricing accepted an invalid size")


def local_tables(w):
    """Build the stripped maps directly from signed copies and one P subtotal."""
    t = len(w)-2
    m = -w[0]
    tables,unit = {},{}
    for s,h in product(SLOTS,repeat=2):
        if s==h:
            continue
        p = 3-s-h
        is_d = s>p
        direct = tuple(zip(*heavy.columns(w,s,h)))
        rows = [[0]*t for _ in w]
        for i,v in enumerate((h,*range(3,len(w)))):
            if is_d:
                rows[v][i] = m*(1 if w[v]>0 else -1)
                rows[p][i] = -m*(1 if w[p]>0 else -1)
            else:
                rows[v][i] = m
                rows[p][i] = -w[v]*(1 if w[p]>0 else -1)
        for y,row in enumerate(rows):
            d = int(is_d and y<3)
            assert tuple(row)==tuple(x*m**d for x in direct[y])
            unit[s,h,y] = d
        tables[s,h] = rows
    return tables,unit


def live(p):
    return tuple(tuple(c for c in CODES if all(p[j]!=s for j in AXES[c][s]))
                 for s in SLOTS)


def run(t,m):
    w = heavy.medium(t,m)
    assert m>1
    heavy.pairings(w)
    matrices,degree = local_tables(w)
    n,side = 2*t*t,t+2
    rng = Random(83108+t)
    A,B = [[rng.randrange(-7,8) for _ in range(n*n)] for s in range(2)]
    transform = {}
    for s,c in product(SLOTS,CODES):
        if block(c,s)!=c:
            continue
        i,j = (t*t*((c>>h)&1) for h in ORDER[s])
        if s==2:
            transform[s,c] = [0]*side**4
            continue
        v = [(A,B)[s][(i+a)*n+j+b] for a,b in product(range(t*t),repeat=2)]
        sizes = [t]*4
        for axis in PASSES[s]:
            v = along(v,axis,matrices[s,ORDER[s][axis//2]],sizes)
        transform[s,c] = v

    centers = [[c for c in CODES if j in OMIT[c][j//2]] for j in range(6)]
    observed = {(s,c):{} for s,c in transform}
    anchor = t+1

    def wire(p,s,c):
        """A signature uniquely specifies a coefficient row up to its sign."""
        address = tuple(p[j] for j in AXES[c][s])
        assert s not in address
        flag = heavy.route(p,s)
        e = flag-heavy.power(s,address)
        assert e+sum(degree[s,ORDER[s][axis//2],y] for axis,y in enumerate(address))==flag
        index = ((address[0]*side+address[1])*side+address[2])*side+address[3]
        b = block(c,s)
        observed[s,b].setdefault(address,set()).add(e)
        return b,index,e

    def read(s,row):
        b,i,e = row
        num = transform[s,b][i]
        if e>=0:
            return num*m**e
        v,r = divmod(num,m**(-e))
        assert r==0
        return v

    def scatter(row,v):
        b,i,e = row
        # Clear a further m^4 for all powers in the transposed test stage.
        assert e>=-4
        transform[2,b][i] += v*m**(4+e)

    alias,values,pairs = {},[],[]
    savings = [0]*3
    for center in range(6):
        s,bit = divmod(center,2)
        for i,j,k,l in product(range(3,side),range(3,side),range(side),range(side)):
            if s in (k,l) or k==l<3:
                continue
            p,q = addresses(s,bit,anchor,i,j,k,l)
            if heavy.route(p,s)!=heavy.route(q,s):
                continue
            pair = None
            for proj,direction in ((p,1),(q,-1)):
                assert all(live(proj))
                ids = [c for c in centers[center] if orientation(c)==direction]
                assert len(ids)==2 and all(sign(c,s)==(-1 if bit and direction<0 else 1)
                                           for c in ids)
                signature = sorted(wire(proj,s,c) for c in ids)
                if pair is None:
                    pair = signature
                assert pair==signature and (center,proj,direction) not in alias
                alias[center,proj,direction] = len(pairs)
            savings[s] += 1
            pairs.append((s,pair))
            values.append(sum(read(s,row) for row in pair) if s!=2 else 0)

    stars = [{} for _ in range(6)]
    adds = [0]*3
    alias_reads = set()

    def project(p,s,ids):
        out = []
        for bit in (0,1):
            center = 2*s+bit
            active = tuple(c for c in centers[center] if c in ids)
            if not active:
                continue
            q = p[:center]+(anchor,)+p[center+1:]
            assert heavy.route(q,s)==heavy.route(p,s)
            if q not in stars[center]:
                adds[s] += len(active)-1
                assert active==tuple(c for c in centers[center]
                                     if all(q[j]!=s for j in AXES[c][s]))
                v = 0
                for direction in (1,-1):
                    key = center,q,direction
                    if key in alias:
                        alias_reads.add(key)
                        if s!=2:
                            v += (-1 if bit and direction<0 else 1)*values[alias[key]]
                    else:
                        for c in active:
                            if orientation(c)==direction:
                                sig = wire(q,s,c)
                                if s!=2:
                                    v += sign(c,s)*read(s,sig)
                stars[center][q] = v
            out.append((center,q))
        adds[s] += len(out)-1
        return out

    count = 0
    for p in product(range(side),repeat=6):
        active = live(p)
        if not all(active):
            continue
        count += 1
        weight = prod(w[y] for y in p)
        assert abs(weight)==m**sum(heavy.route(p,s) for s in SLOTS)
        r = 1 if weight>0 else -1
        for s in (0,1):
            r *= sum(stars[j][k] for j,k in project(p,s,active[s]))
        for j,k in project(p,2,active[2]):
            stars[j][k] += r
    assert alias_reads==set(alias)
    assert count==cost(t)[1]
    assert adds==[sum(x*(t-1)**i for i,x in enumerate(ADDS))]*3

    # Reverse the Z joins, then reuse each transposed pair exactly once.
    for center in (4,5):
        for q,v in stars[center].items():
            for direction in (1,-1):
                key = center,q,direction
                if key in alias:
                    values[alias[key]] += v*(-1 if center%2 and direction<0 else 1)
                else:
                    for c in centers[center]:
                        if orientation(c)==direction and all(q[j]!=2 for j in AXES[c][2]):
                            scatter(wire(q,2,c),sign(c,2)*v)
    for (s,pair),v in zip(pairs,values):
        if s==2:
            for row in pair:
                scatter(row,v)
    C = [None]*(n*n)
    for c in range(4):
        v = transform[2,c]
        sizes = [side]*4
        for axis in reversed(PASSES[2]):
            mat = tuple(zip(*matrices[2,ORDER[2][axis//2]]))
            v = along(v,axis,mat,sizes)
        i,j = (t*t*((c>>h)&1) for h in ORDER[2])
        for a,b in product(range(t*t),repeat=2):
            routed,rem = divmod(v[a*t*t+b],m**16)
            assert rem==0
            C[(i+a)*n+j+b] = routed
    reference = [sum(A[i*n+h]*B[h*n+j] for h in range(n))
                 for i,j in product(range(n),repeat=2)]
    assert C==reference

    # Count actual address visits and every scale used in a live P subtotal.
    copies,pivots,fibres = [0]*3,[0]*3,[0]*3
    for (s,_),reads in observed.items():
        copies[s] += sum(len(powers-{0}) for powers in reads.values())
        needed = set(reads)
        for axis in reversed(PASSES[s]):
            h = ORDER[s][axis//2]
            p = 3-s-h
            prior = set()
            for addr in needed:
                if addr[axis]==p:
                    pivots[s] += int(s<p)
                    fibres[s] += 1
                    for digit in (h,*range(3,side)):
                        prior.add(addr[:axis]+(digit,)+addr[axis+1:])
                else:
                    prior.add(addr)
            needed = prior
    extra = [copies[s]+pivots[s]+2*(t-1)**2*((t+1)**2-2)-savings[s] for s in SLOTS]
    maps_full = [(t-1)*fibres[s]+adds[s]-savings[s]+copies[s]+pivots[s] for s in SLOTS]
    charge = sum(maps_full)+count-n*n+count
    pricing = heavy.circuit(t,1)
    assert extra==pricing['scales_and_lost_aliases']
    assert charge==pricing['cost_m_above_one']
    return dict(t=t,m=m,n=n,outputs_checked=len(C),point_products=count,
                projection_adds=adds,reused_pairs=savings,copies=copies,pivot_scales=pivots,
                unique_wires=sum(len(powers) for r in observed.values() for powers in r.values()),
                total_charge=charge,output_abs_sum=sum(map(abs,C)))


if __name__ == '__main__':
    guard()
    check_structure()
    print(json.dumps([run(t,m) for t,m in ((3,2),(4,3),(5,2))],indent=2))
