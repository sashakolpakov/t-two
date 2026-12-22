"""Exact partition counts for eight rows on three through six labels."""
from itertools import combinations, combinations_with_replacement, product
from math import comb, prod
import numpy as np
import cycle_eight


def minimum(n, split):
    # Put a singleton first. Relabel so its multiplicities decrease.
    a,b,c = split
    assert a==1 and a+b+c==n
    labels = range(n)
    pairs = [list(combinations(labels,d)) for d in (b,c)]
    choices = [[(j,k) for j,x in enumerate(pairs[0]) for k,y in enumerate(pairs[1])
                if len({i,*x,*y})==n] for i in labels]
    best,examined = 513,0
    for mult in combinations_with_replacement(range(9),n):
        if sum(mult)!=8:
            continue
        counts = mult[::-1]
        # Every pair of rows with the same first omission gives two
        # mixed choices. This bound alone can sometimes skip a family.
        if sum(m*m for m in counts)>=best:
            continue
        groups = [list(combinations_with_replacement(opts,m))
                  for opts,m in zip(choices,counts,strict=True)]
        length = prod(map(len,groups))
        assert length==prod(comb(comb(n-1,b)+m-1,m) for m in counts)
        weights = np.zeros(tuple(map(len,pairs)),dtype=np.int16)
        for i,opts in enumerate(choices):
            for j,k in opts:
                weights[j,k] = counts[i]
        # Within each singleton group rows are interchangeable. Store the
        # multiplicities of both remaining omissions, then contract them.
        dims = tuple(map(len,groups))
        arrays = []
        for side,options in enumerate(pairs):
            hist = np.zeros((*dims,len(options)),dtype=np.int16)
            for i,group in enumerate(groups):
                local = np.array([np.bincount([p[side] for p in rows],minlength=len(options))
                                  for rows in group],dtype=np.int16)
                shape = [1]*n+[len(options)]
                shape[i] = len(group)
                hist += local.reshape(shape)
            arrays.append(hist.reshape(length,-1))
        scores = ((arrays[0]@weights)*arrays[1]).sum(axis=1)
        examined += length
        if scores.min()<best:
            best = int(scores.min())
            where = np.unravel_index(scores.argmin(),dims)
            witness = [((i,),pairs[0][j],pairs[1][k]) for i,h in enumerate(where)
                       for j,k in groups[i][h]]
    assert best==partitions(witness,n)
    return best,examined,witness


def partitions(rows,n):
    assert len(rows)==8 and all(sorted(sum(r,()))==list(range(n)) for r in rows)
    return sum(len(set(a[0]+b[1]+c[2]))==n for a,b,c in product(rows,repeat=3))


def six_lower_bound():
    """Rule out eight or nine partitions for three pairs of digits."""
    from itertools import permutations
    edges = tuple(combinations(range(6),2))
    families = list(combinations(range(15),8))
    actions = [[edges.index(tuple(sorted((p[i],p[j])))) for i,j in edges]
               for p in permutations(range(6))]
    seen = set()
    representatives = []
    for a in families:
        if a in seen:
            continue
        representatives.append(a)
        seen.update(tuple(sorted(p[i] for i in a)) for p in actions)
    assert seen==set(families)
    full = set(range(6))
    table = [[edges.index(tuple(sorted(full-set(x)-set(y)))) if set(x).isdisjoint(y)
              else 15 for y in edges] for x in edges]
    checked = 0
    for a in representatives:
        for b in families:
            # Each selected third edge has positive degree. A score below
            # ten forces at least seven degree-one edges on distinct rows.
            buckets = [[] for _ in range(16)]
            for x in a:
                for y in b:
                    buckets[table[x][y]].append((x,y))
            singles = [pairs[0] for pairs in buckets[:15] if len(pairs)==1]
            for seven in combinations(singles,7):
                left,right = map(set,zip(*seven))
                if len(left)==len(right)==7:
                    x, = set(a)-left
                    y, = set(b)-right
                    z = table[x][y]
                    if z!=15 and len(buckets[z])<=2:
                        raise AssertionError((seven,x,y,z))
            checked += 1
    return len(representatives),checked


def covered():
    """Minimum when the eight edges are distinct and covered by two stars."""
    edges = tuple(combinations(range(6),2))
    families = sorted({f for center in edges for f in combinations(
        [i for i,e in enumerate(edges) if not set(center).isdisjoint(e)],8)})
    reps = {}
    for f in families:
        degrees = tuple(sorted(sum(v in edges[i] for i in f) for v in range(6)))
        reps[degrees] = f
    assert len(reps)==2
    table = [[edges.index(tuple(sorted(set(range(6))-set(x)-set(y)))) if set(x).isdisjoint(y)
              else 15 for y in edges] for x in edges]
    def feasible(options,left,right):
        if not options:
            return True
        return any(feasible(options[1:],left|{x},right|{y})
                   for x,y in options[0] if x not in left and y not in right)
    best = 17
    for a in reps.values():
        for b in families:
            buckets = [[] for _ in range(16)]
            for x in a:
                for y in b:
                    buckets[table[x][y]].append((x,y))
            for c in families:
                opts = sorted([buckets[z] for z in c],key=len)
                score = sum(map(len,opts))
                if opts[0] and score<best and feasible(opts,set(),set()):
                    best = score
    return len(families),best


if __name__=="__main__":
    import weighted_sections as ws
    for split,expected in [((1,1,1),116),((1,1,2),64),((1,1,3),40),((1,2,2),26)]:
        score,count,rows = minimum(sum(split),split)
        assert score==expected
        print(split,score,count,rows)
    assert six_lower_bound()==(24,154440)
    ws.check_support(8)
    assert partitions([[tuple(ws.centered.bits(x)) for x in row] for row in ws.ROWS[8]],6)==10
    cycle_eight.check_pairs()
    assert partitions(cycle_eight.OMIT,6)==16
    assert covered()==(135,16)
    print("Six paired labels: 10 unrestricted, 16 with distinct edges and two-star covers.")
