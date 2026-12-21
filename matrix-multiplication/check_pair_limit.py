"""Exact checks for the three-label limitation. No timing or searches for rank."""
from itertools import combinations, permutations, product
from collections import Counter
from math import prod
from fractions import Fraction

# Columns are aligned with (A,B,output test). Entry s is its omitted label.
PAIR = ((1,2,0),(2,0,1))
SIX = ("01 23 45","02 14 35","03 25 14","12 45 03","23 15 04","34 02 15")


def check_omissions():
    labels = range(3)
    rows = tuple(permutations(labels))

    def partition(order,pick):
        return len({order[pick[s]][s] for s in labels})==3

    # A third task added to a pair forces a mixed partition.
    for order in product(rows,repeat=3):
        assert any(len(set(pick))>1 and partition(order,pick)
                   for pick in product(labels,repeat=3))

    # For each mixed choice of two tasks one singleton survives, with
    # each of the six possible common maps forced once.
    forced = set()
    for pick in product(range(2),repeat=3):
        if len(set(pick))==1:
            continue
        live = [[s for s in labels if PAIR[pick[s]][s]!=l] for l in labels]
        assert sorted(map(len,live))==[1,2,3]
        l = next(i for i,k in enumerate(live) if len(k)==1)
        assert live[l]==[l]
        forced.add((l,pick[l]))
    assert forced==set(product(labels,range(2)))
    triples = [r.split() for r in SIX]
    for pick in product(range(6),repeat=3):
        covered = "".join(triples[i][s] for s,i in enumerate(pick))
        assert (len(set(covered))==6)==(len(set(pick))==1)


def check_lift(t):
    """Expand all coefficients at small sizes with disjoint deleted lines.

    Common map E_i = e_i-e_0, partners F_i=e_i, G_i=e_i-[i=1] 1.
    A positive task uses F, a negative task G, on its noncommon label.
    """
    def form(s,p):
        terms = {}
        for r in range(2):
            other = 3-s-PAIR[r][s]
            for i,j in product(range(1,t+1),repeat=2):
                weight = ((p[s]==i)-(p[s]==0))*((p[other]==j)-(r==1 and j==1))
                if weight:
                    d = {s:i,other:j}
                    axes = ((2,0),(0,1),(2,1)) if not r else ((0,1),(1,2),(0,2))
                    a,b = axes[s]
                    terms[r,d[a],d[b]] = weight
        return terms

    table = Counter()
    hits = Counter()
    for p in product(range(t+1),repeat=3):
        factors = [form(s,p) for s in range(3)]
        dead = [s for s,m in enumerate(factors) if not m]
        assert len(dead)<=1
        if dead:
            hits[dead[0]] += 1
            continue
        for indices in product(*factors):
            table[indices] += prod(f[k] for f,k in zip(factors,indices,strict=True))
    assert hits==Counter({s:t+1 for s in range(3)})
    expected = Counter(((s,i,h),(s,h,j),(s,i,j)) for s in range(2)
                       for i,h,j in product(range(1,t+1),repeat=3))
    assert table==expected
    assert (t+1)**3-sum(hits.values())==t**3+3*t*t-2


def check_binary_slots():
    # Each slot has seven projective points. Every pair is independent.
    # For any triple at least two slots have rank three.
    slots = [
        ("1001","0011","1000","0001","1100","n010","010n"),
        ("1001","1000","010n","n010","0001","1100","0011"),
        ("1001","001n","0101","1010","n100","0001","1000")]
    def rank(rows):
        a = [[Fraction(-1 if j=="n" else int(j)) for j in r] for r in rows]
        k = 0
        for col in range(4):
            for i in range(k,len(a)):
                if a[i][col]:
                    a[i],a[k] = a[k],a[i]
                    for j in range(k+1,len(a)):
                        q = a[j][col]/a[k][col]
                        a[j] = [x-q*y for x,y in zip(a[j],a[k])]
                    k += 1
                    break
        return k

    for d in (2,3):
        for pick in combinations(range(7),d):
            rs = [rank([slot[i] for i in pick]) for slot in slots]
            assert min(rs)>=2 and rs.count(d)>=2
    for a,b,c in product(range(4),repeat=3):
        def read(x):
            return -1 if x=="n" else int(x)
        coef = sum(read(l[a])*read(r[b])*read(o[c])
                   for l,r,o in zip(*slots,strict=True))
        assert coef==int(a%2==b//2 and c==a//2*2+b%2)
    kinds = Counter()
    for rows in product(permutations(range(3)),repeat=3):
        alpha,beta,gamma = zip(*rows)
        if len(set(gamma))!=3:
            i,j = next((i,j) for i,j in permutations(range(3),2) if gamma[i]==gamma[j])
            assert len({alpha[i],beta[i],gamma[j]})==3
            kinds["equal"] += 1
            continue
        if len(set(alpha))<3 or len(set(beta))<3:
            i,j = next((i,j) for i,j in permutations(range(3),2)
                       if alpha[i]==alpha[j] or beta[i]==beta[j])
            assert alpha[i]!=beta[j]
            # A partition survives, another term is a centered singleton.
            k = gamma.index(3-alpha[i]-beta[j])
            l = gamma.index(alpha[i] if alpha[i]==alpha[j] else beta[j])
            assert l!=k and len({alpha[i],beta[j],gamma[k]})==3
            kinds["singleton"] += 1
            continue
        i = 0
        j = gamma.index(alpha[i])
        k = gamma.index(beta[i])
        assert alpha[j]==beta[i]==gamma[k] and beta[j]==gamma[i]
        assert len({alpha[i],beta[j],gamma[k]})==3
        assert gamma[k] not in (alpha[i],beta[j],gamma[i])
        kinds["flatten"] += 1
    assert kinds==dict(equal=168,singleton=36,flatten=12)


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    check_omissions()
    check_binary_slots()
    for t in range(2,7):
        check_lift(t)
    gaps = [(1<<k)**3+3*(1<<k)**2-2-2*7**k for k in range(1,6)]
    assert gaps==[4,12,16,60,2224] and 8**6>2*7**6
    print("Three-label partition checks, six-label witness and exact split pivots passed.")
    print("Pair product excess for t=2,4,8,16,32:",gaps)


if __name__=="__main__":
    main()
