"""Six-label, two-star grids with distinct omission edges.

Run python3 -B -S compact_grid.py. See compact-grid.md for the scope of
the parity obstruction and the assumptions on the one-axis sections.
"""
from collections import Counter
from csv import DictReader
from itertools import combinations, permutations, product
from pathlib import Path

from binary_orientation import directions
from cycle_weights import cost
from weighted_sections import kernels


def columns(slot,size):
    center = {2*slot,2*slot+1}
    edges = sorted((1<<a)+(1<<b) for a,b in combinations(range(6),2)
                   if a in center or b in center)
    for g in combinations(edges,size):
        yield g,tuple(sum(e>>i&1 for e in g) for i in range(6))


def canonical(groups):
    """Quotient out permutations of slots and flips inside each center pair."""
    for p in permutations(range(3)):
        for flip in product((0,1),repeat=3):
            move = [2*p[i]+(j^flip[i]) for i in range(3) for j in (0,1)]
            target = [None]*3
            for i,g in enumerate(groups):
                target[p[i]] = tuple(sorted(sum((e>>a&1)<<move[a] for a in range(6))
                                            for e in g))
            if tuple(target)<groups:
                return False
    return True


def matchings(triples,size):
    """Fix the row numbering by the first slot."""
    def extend(chosen,second,third):
        if len(chosen)==size:
            yield chosen
        else:
            for i,j,k in triples:
                if i==len(chosen) and j not in second and k not in third:
                    yield from extend(chosen+[(i,j,k)],second|{j},third|{k})
    yield from extend([],set(),set())


def kernel(rows):
    """Subsets summing to zero in four binary coordinates."""
    return {s for k in range(8) for s in combinations(range(7),k)
            if all(sum(rows[i][j] for i in s)%2==0 for j in range(4))}


def binary_words():
    rows = [directions(slot,0) for slot in range(3)]
    rel = [kernel(slot) for slot in rows]
    # The two adjacent transpositions generate every slot permutation.
    for reorder,rename in (((1,0,2),(0,1,3,2,6,5,4)),((0,2,1),(0,6,3,2,4,5,1))):
        for s in range(3):
            if {tuple(sorted(rename[i] for i in u)) for u in rel[s]} != rel[reorder[s]]:
                raise ArithmeticError("term symmetries")
    words = {}
    for i,j,k in product(range(7),repeat=3):
        words[i,j,k] = sum((x*y*z%2)<<(16*a+4*b+c)
                           for a,x in enumerate(rows[0][i])
                           for b,y in enumerate(rows[1][j])
                           for c,z in enumerate(rows[2][k]))
    target = sum(1<<(16*(2*i+h)+4*(2*h+j)+2*i+j) for i,h,j in product((0,1),repeat=3))
    for i in range(7):
        target ^= words[i,i,i]
    if target:
        raise ArithmeticError("binary diagonal")
    return words


def check(size):
    if size==7:
        words = binary_words()
        codes = tuple(permutations(range(7)))
    else:
        # Bits 0,1,2 are ignored by slots 0,1,2 respectively.
        words = {(i,j,k):1<<((i&6)*64+(j&5)*8+(k&3)) for i,j,k in product(range(8),repeat=3)}
        codes = tuple((0,)+p for p in permutations(range(1,8)))
    tally = Counter()
    labeled = representatives = 0
    for choice in product(*(columns(slot,size) for slot in range(3))):
        if any(sum(d)!=size for d in zip(*(item[1] for item in choice))):
            continue
        labeled += 1
        groups = tuple(item[0] for item in choice)
        if not canonical(groups):
            continue
        representatives += 1
        triples = [(i,j,k) for i,j,k in product(range(size),repeat=3)
                   if groups[0][i]|groups[1][j]|groups[2][k]==63]
        pure = all(all(e!=(3<<(2*s)) for e in g) for s,g in enumerate(groups))
        for matching in matchings(triples,size):
            indices = list(zip(*matching))
            off = [tuple(col.index(j) for col,j in zip(indices,key))
                   for key in triples if key not in matching]
            count = 0
            for perm in codes:
                value = 0
                for i,j,k in off:
                    value ^= words[perm[i],perm[j],perm[k]]
                count += value==0
            tally[pure,len(off),count] += 1
    print(size,"rows, degree-compatible graphs",labeled,"representatives",representatives,
          "matchings",sum(tally.values()))
    print("  (cross-only, off-diagonals, passing codes) -> matchings",sorted(tally.items()))
    return labeled,representatives,tally


def prices():
    with Path(__file__).with_name("practical-orders.tsv").open() as table:
        saved = {int(r["order"]):int(r["revised"]) for r in DictReader(table,delimiter="\t")
                 if r["field"]=="real" and r["order"] in ("512","1024")}
    for t,k,rank,linear in ((8,4,820325,1043455),(16,2,31969861,37769055)):
        d,r,left,right,decoder = cost(t)
        if (d,r,left,right,decoder-r+d*d)!=(2*t*t,rank,linear,linear,linear):
            raise ArithmeticError("cycle price")
        n = d*k
        total = (2*k-1)*k*k*r+k*k*(left+right+decoder)
        need,rem = divmod(saved[n]-2*r*k**3+n*n,3*k*k)
        if rem or total<=saved[n]:
            raise ArithmeticError("budget")
        print("Order",n,"cycle",total,"revised",saved[n],"strict budget",need)


def witnesses(t):
    """Test active maps on digits 1,3,5, with physical labels 3,5,7."""
    weights,scale,maps = kernels(t,unit=True)
    if scale!=1:
        raise ArithmeticError("normalized sections required")
    for (r,h,s),mat in maps.items():
        a,b = ((1,3),(1,5),(3,5))[s]
        actual = [row[a]-row[b] for row in mat]
        expected = [int(j==a+2)-int(j==b+2) for j in range(t+2)]
        if actual!=expected and actual!=[-x for x in expected]:
            raise ArithmeticError(("ordinary witness",r,h,s))
        if sum(w*x for w,x in zip(weights,actual,strict=True)):
            raise ArithmeticError("weighted mean")


def verify():
    for t in (8,16):
        witnesses(t)
    seven = Counter({(True,5,0):2,(False,7,0):4,(False,8,0):10,
                     (False,9,0):4,(False,10,0):8,(False,11,0):7})
    eight = Counter({(True,8,8):4,(False,12,0):2,(False,14,0):5})
    if check(7)!=(536,21,seven) or check(8)!=(29,3,eight):
        raise ArithmeticError("changed graph or parity counts")
    prices()


if __name__=="__main__":
    verify()
