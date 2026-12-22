"""Exact operation counts for 8 to 27 rows on six to nine labels.

A center is a slot that never omits its label. A dash indicates use
of the three-zero weighted sections. Rows are indexed by block code.
"""
from collections import Counter
from functools import cache, reduce
from itertools import combinations, permutations, product
from math import prod
from operator import and_
import csv
import sys

import cycle_eight as cycle
import cycle_alias
import weighted_sections
import projected_grid

# Numbering labels from zero, each mask has bit j for label j.
GRIDS = {
    "6-cycle": ("------",tuple(tuple(sum(1<<j for j in o) for o in row) for row in cycle.OMIT)),
    "7-center": ("0112---",((6,24,97),(10,65,52),(18,9,100),(34,72,21),
                           (12,48,67),(68,40,19),(24,33,70),(40,80,7))),
    "7-cover": ("01-----",((6,24,97),(10,36,81),(18,33,76),(34,72,21),
                          (66,48,13),(40,68,19),(48,65,14),(96,5,26))),
    "8-center": ("00011222",((24,224,7),(72,162,21),(136,97,22),(48,194,13),
                             (144,100,11),(96,134,25),(160,69,26),(192,35,28))),
    "8-cover": ("001122--",((12,50,193),(20,35,200),(68,176,11),(132,49,74),
                            (40,208,7),(48,193,14),(96,19,140),(160,82,13))),
    "9-center": ("011112222",((38,448,25),(138,352,21),(82,416,13),(162,321,28),
                              (292,193,26),(280,224,7),(328,161,22),(400,97,14))),
    "8-wide": ("--------",((3,28,224),(9,148,98),(17,162,76),(33,74,148),
                            (65,38,152),(6,152,97),(66,21,168),(12,112,131),
                            (36,73,146),(68,49,138),(132,50,73),(24,224,7),
                            (40,82,133),(80,131,44),(160,13,82),(192,11,52))),
    "9-twelve": ("000111222",projected_grid.TWELVE),
    "9-wide": ("---------",tuple(r for i,r in enumerate(weighted_sections.ROWS[29]) if i not in (12,13))),
}


def bits(x):
    return tuple(j for j in range(x.bit_length()) if x>>j&1)


def split(name):
    # Blocks in column, row, inner order, with slot s ignoring digit s.
    return {"8-wide":(4,2,2),"9-twelve":(2,2,3),"9-wide":(3,3,3)}.get(name,(2,2,2))


def block(name,i,s):
    a,b,c = split(name)
    digits = (i%a,i//a%b,i//(a*b))
    return tuple(digits[h] for h in cycle.ORDER[s])


@cache
def validate(name):
    centers,rows = GRIDS[name]
    full = (1<<len(centers))-1
    shape = tuple(x.bit_count() for x in rows[0])
    assert len(rows)==prod(split(name)) and sum(shape)==len(centers)
    for a,b,c in rows:
        assert a|b|c==full and tuple(x.bit_count() for x in (a,b,c))==shape
        for j,s in enumerate(centers):
            assert s=="-" or not (a,b,c)[int(s)]>>j&1
    count = sum(x[0]|y[1]|z[2]==full for x,y,z in product(rows,repeat=3))
    if name=="6-cycle":
        assert count==16
        cycle.check_pairs()
    else:
        assert count==len(rows)
    return shape


def cover_numbers(name):
    centers,rows = GRIDS[name]
    return tuple(min(h.bit_count() for h in range(1,1<<len(centers))
                     if all(h&x for x in col)) for col in zip(*rows))


def seven_obstruction():
    """The two pair columns cannot both have a two-vertex cover."""
    edges = [1<<i|1<<j for i,j in combinations(range(7),2)]
    def families(h):
        return combinations([x for x in edges if x&h],8)
    # Normalize one cover to 01, then quotient by its stabilizer.
    actions = [{e:sum(1<<p[j] for j in bits(e)) for e in edges}
               for p in permutations(range(7)) if set(p[:2])=={0,1}]
    first = {min(tuple(sorted(p[e] for e in a)) for p in actions) for a in families(3)}
    second = {b for h in edges for b in families(h)}
    assert (len(first),len(second))==(6,3465)
    def match(options,used):
        if not options:
            return True
        return any(match(options[1:],used|y) for y in options[0] if not y&used)
    for a,b in product(first,second):
        multiplicity = Counter(x|y for x in a for y in b if not x&y)
        options = sorted([[1<<j for j,y in enumerate(b) if not x&y and multiplicity[x|y]==1]
                          for x in a],key=len)
        assert not match(options,0)
    return len(first)*len(second)


@cache
def patterns(name):
    """Each live pattern records an exceptional set and three row masks."""
    centers,rows = GRIDS[name]
    choices = [(-1,)+tuple(s for s in range(3) if str(s)!=c) for c in centers]
    flags = [[sum(1<<i for i,row in enumerate(rows) if row[s]>>j&1)
              for s in range(3)] for j in range(len(centers))]
    out = []
    def visit(j,special,active):
        if j==len(centers):
            out.append((special,tuple(active)))
            return
        visit(j+1,special,active)
        for s in choices[j][1:]:
            new = active[s]&flags[j][s]
            if new:
                nxt = active.copy()
                nxt[s] = new
                visit(j+1,special|1<<j,nxt)
    visit(0,0,[(1<<len(rows))-1]*3)
    return out


@cache
def wide_joins(name,s):
    """Group by a shared omitted label, recursively, on larger supports."""
    centers,rows = GRIDS[name]
    coeff = Counter()
    def join(a,b):
        omit = reduce(and_,(rows[i][s] for i in bits(a|b)))
        for special,active in patterns(name):
            if not special&omit and active[s]&a and active[s]&b:
                coeff[len(centers)-special.bit_count()-omit.bit_count()] += 1
        return a|b
    def tree(u):
        if u.bit_count()==1:
            return u
        groups = [sum(1<<i for i in bits(u) if rows[i][s]>>j&1) for j in range(len(centers))]
        a = max((g for g in groups if g!=u),key=int.bit_count)
        assert 0<a<u
        return join(tree(a),tree(u^a))
    remaining = (1<<len(rows))-1
    if name=="9-wide":
        # Delete rows 12 and 13 to allow four covering vertices in every slot.
        partial = []
        for j in bits((153,232,102)[s]):
            a = sum(1<<i for i in bits(remaining) if rows[i][s]>>j&1)
            assert a
            partial.append(tree(a))
            remaining ^= a
        assert not remaining
        reduce(join,partial)
    else:
        tree(remaining)
    return coeff


def joins(name,t,s):
    centers,rows = GRIDS[name]
    if name=="9-twelve":
        return sum(c*(t-1)**i for i,c in enumerate(projected_grid.TWELVE_H))
    if len(rows)>8:
        return sum(c*(t-1)**i for i,c in wide_joins(name,s).items())
    @cache
    def occupied(omit):
        freq = [0]*256
        for special,active in patterns(name):
            if not special&omit:
                freq[active[s]] += (t-1)**(len(centers)-special.bit_count()-omit.bit_count())
        for j in range(8):
            for i in range(256):
                if i>>j&1:
                    freq[i] += freq[i^(1<<j)]
        return [freq[255]-freq[255^i] for i in range(256)]
    best = [0]*256
    for u in range(1,256):
        if u.bit_count()==1:
            continue
        omit = reduce(and_,(rows[i][s] for i in bits(u)))
        q = occupied(omit)
        rest = u^(u&-u)
        a = rest
        costs = []
        while a:
            b = u^a
            costs.append(best[a]+best[b]+q[a]+q[b]-q[u])
            a = (a-1)&rest
        best[u] = min(costs)
    return best[-1]


def axis_order(name,i,h):
    if name=="6-cycle":
        return cycle.OMIT[i][h]
    centers,rows = GRIDS[name]
    return sorted(bits(rows[i][h]),key=lambda j:(centers[j],j))


def stems(name,t,s):
    # Sharing across rows for a repeated block with identical digit roles.
    # The omitted slot h fixes both active slots and their order.
    centers,rows = GRIDS[name]
    signatures = set()
    for i in range(len(rows)):
        roles = tuple(centers[j] for h in cycle.ORDER[s] for j in axis_order(name,i,h))
        signatures.add((block(name,i,s),roles))
    return sum((t-1)*t**(len(r)-d)*((t+1)**d-t**d)
               for _,r in signatures for d in [r.count("-")+r.count(str(s))])


@cache
def maps(name,t):
    assert t>=2 and t%2==0
    centers,rows = GRIDS[name]
    shape = validate(name)
    points = sum((t-1)**(len(centers)-special.bit_count()) for special,_ in patterns(name))
    values = [joins(name,t,s)+stems(name,t,s) for s in range(3)]
    values[2] += points-prod(split(name)[:2])*t**(shape[0]+shape[1])
    if name=="6-cycle":
        r,x,y,z = cycle.cost(t)
        assert (points,*values)==(r,x,y,z)
        values = cycle_alias.cost(t)[2:]
    return points,tuple(values)


def price(name,n,t):
    shape = validate(name)
    scales = [b*t**a for a,b in zip(shape,split(name))]
    col,row,inner = ((n+d-1)//d for d in scales)
    points,(a,b,c) = maps(name,t)
    products = points*row*col*inner
    linear = a*row*inner+b*inner*col+c*row*col
    total = 2*products-points*row*col+linear
    return dict(n=n,grid=name,digit=t,rows=row,inner=inner,columns=col,
                points=points,products=products,map_ops=linear,total=total)


def report():
    for exp in range(8,25):
        n = 1<<exp
        for name in GRIDS:
            max_digit = (exp-1)//max(validate(name))+1
            yield min((price(name,n,1<<i) for i in range(1,max_digit+1)),key=lambda r:r["total"])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    assert seven_obstruction()==20790
    records = list(report())
    writer = csv.DictWriter(sys.stdout,fieldnames=list(records[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
