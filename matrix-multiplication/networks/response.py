"""Check boundary responses, star factorizations and mixed variations over Q.

Run python3 -B -S networks/response.py >networks/response.json. Vertices
are listed with boundary first. W_ij = -Lambda_ij for distinct terminals.
A star with parameter (t,p) has edge conductances t*p_i, sum(p) = 1.
"""
from fractions import Fraction as Q
from itertools import combinations, permutations
import json


def laplacian(names, edges):
    a = [[Q(0) for _ in names] for _ in names]
    for x,y,g in edges:
        i,j = names.index(x),names.index(y)
        assert i != j
        for u,v in ((i,j),(j,i)):
            a[u][u] += Q(g)
            a[u][v] -= Q(g)
    return a


def transpose(a):
    return list(map(list, zip(*a)))


def mul(a,b):
    cols = transpose(b)
    return [[sum(x*y for x,y in zip(r,c,strict=True)) for c in cols] for r in a]


def combine(a,b,scale=1):
    return [[x+scale*y for x,y in zip(r,c,strict=True)] for r,c in zip(a,b,strict=True)]


def solve(a,b):
    m = [x+y for x,y in zip(a,b,strict=True)]
    n = len(m)
    for i in range(n):
        j = next((j for j in range(i,n) if m[j][i]),None)
        if j is None:
            raise ValueError("singular grounded interior block")
        m[i],m[j] = m[j],m[i]
        m[i] = [x/m[i][i] for x in m[i]]
        for j in range(n):
            if i != j:
                m[j] = [x-m[j][i]*y for x,y in zip(m[j],m[i])]
    return [r[n:] for r in m]


def schur(a,b):
    h = [[Q(i==j) for j in range(b)] for i in range(b)]
    h += solve([r[b:] for r in a[b:]], [[-v for v in r[:b]] for r in a[b:]])
    currents = mul(a,h)
    assert not any(map(any,currents[b:]))
    return currents[:b],h


def edge_list(w):
    return [(i,j,w[i][j]) for i,j in combinations(range(len(w)),2) if w[i][j]]


def stars(a,b):
    """A pivot with remaining boundary spokes g and pivot d adds g_i*g_j/d
    on each off-diagonal. Normalize g only for constructing the new star.
    """
    terms = []
    while len(a)>b:
        d = a[b][b]
        g = [-r[b] for r in a[:b]]
        if not d:
            raise ValueError("zero scalar pivot")
        if any(g):
            total = sum(g)
            if total == 0:
                raise ValueError("no finite star with these signed spokes")
            terms.append((total*total/d,[x/total for x in g]))
        keep = [j for j in range(len(a)) if j != b]
        a = [[a[i][j]-a[i][b]*a[b][j]/d for j in keep] for i in keep]
    return terms,a


def realize(names, direct, terms):
    """Build the new network, then independently eliminate its star centers."""
    b = len(names)
    edges = list(direct)
    for j,(t,p) in enumerate(terms):
        assert t and len(p)==b and sum(p)==1
        edges.extend((x,b+j,t*y) for x,y in zip(names,p))
    ans,_ = schur(laplacian(list(names)+list(range(b,b+len(terms))),edges),b)
    return ans


def det_jet(a,k,j,rows,cols):
    """Leibniz determinant in Q[x,y]/(x^2,y^2), coefficients 1,x,y,xy."""
    total = [Q(0)]*4
    for perm in permutations(range(len(rows))):
        sign = (-1)**sum(i>l for i,l in combinations(perm,2))
        f,g,h,z = sign,0,0,0
        for r,p in zip(rows,perm):
            c = cols[p]
            u,v,w = a[r][c], k[r][c], j[r][c]
            f,g,h,z = f*u, g*u+f*v, h*u+f*w, z*u+g*w+h*v
        total = [s+t for s,t in zip(total,(f,g,h,z))]
    return total


def variation(a,b,h,response,k,j):
    # First derivative H^T K H. Mixed second derivative uses only the
    # two signed interior current changes and two grounded solves.
    kh,jh = mul(k,h),mul(j,h)
    dk,dj = mul(transpose(h),kh),mul(transpose(h),jh)
    cross = mul(transpose(kh[b:]),solve([r[b:] for r in a[b:]],jh[b:]))
    mixed = combine(cross,transpose(cross))  # negative of the derivative
    inner = list(range(b,len(a)))
    d,e,f,g = det_jet(a,k,j,inner,inner)
    for i in range(b):
        for l in range(b):
            u,v,w,z = det_jet(a,k,j,inner+[i],inner+[l])
            # Bordered minor = determinant of grounded block times Lambda_il.
            r = response[i][l]
            assert u == d*r and v == d*dk[i][l]+e*r and w == d*dj[i][l]+f*r
            assert z == -d*mixed[i][l]+e*dj[i][l]+f*dk[i][l]+g*r
    return dk,[[-x for x in r] for r in mixed]


def test(boundary,interior,edges):
    b = len(boundary)
    names = boundary+interior
    a = laplacian(names,edges)
    response,h = schur(a,b)
    assert response == transpose(response) and all(sum(r)==0 for r in response)
    assert all(sum(r)==1 for r in h)
    # Grounding a terminal before elimination yields the same principal minor.
    grounded,_ = schur([r[1:] for r in a[1:]],b-1)
    assert grounded == [r[1:] for r in response[1:]]
    terms,reduced = stars(a,b)
    direct = [(i,j,g) for i,j,g in edges if i in boundary and j in boundary]
    assert response == reduced == realize(boundary,direct,terms)
    out = dict(boundary=boundary, interior=interior, response=response,
               W={boundary[i]+boundary[j]:-g for i,j,g in edge_list(response)},
               harmonic=h[b:], stars=[dict(t=t,p=p) for t,p in terms])
    if interior:
        def change(weights):
            return laplacian(names,[(i,j,weights[l%len(weights)]) for l,(i,j,_) in enumerate(edges)])
        k,j = change((1,-2,3)),change((-1,2,1,-3))
        first,mixed = variation(a,b,h,response,k,j)
        out.update(first=first,mixed=mixed)
    return out


def run():
    four = "1234"
    square = [(i,j,1) for i,j in ("12","23","34","41")]
    complete = lambda v: [(i,j,1) for i,j in combinations(v,2)]
    tree = [(i,j,1) for i,j in ("1u","2u","3v","4v","uv")]
    a = test(four,"uv",tree)
    assert a["W"] == {i+j:Q(3 if i+j in ("12","34") else 1,8)
                      for i,j in combinations(four,2)}
    p = [Q(3,8),Q(3,8),Q(1,8),Q(1,8)]
    assert a["harmonic"] == [p,p[::-1]]
    assert a["stars"] == [dict(t=Q(4,3),p=[Q(1,2),Q(1,2),0,0]),dict(t=Q(8,3),p=p[::-1])]
    coeff = lambda i,j: [row[i]*row[j] for row in a["harmonic"]]
    weights = solve([coeff(0,1),coeff(2,3)],[[Q(3,8)],[Q(3,8)]])
    cross = mul([coeff(0,2)],weights)[0][0]
    assert weights == [[Q(12,5)],[Q(12,5)]] and cross == Q(9,40) != a["W"]["13"]
    a["fixed_harmonic"] = dict(forced_weights=transpose(weights)[0], wrong_cross=cross)
    cycle,clique = test(four,"",square),test(four,"",complete(four))
    # Realize a bare boundary graph entirely by new interior stars.
    for example,edges in [(cycle,square),(clique,complete(four))]:
        reps = [(Q(4),[Q(int(i in (u,v)),2) for i in four]) for u,v,_ in edges]
        assert example["response"] == realize(four,[],reps)
    assert clique["response"] == realize(four,[],[(Q(16),[Q(1,4)]*4)])
    opposite = test("13","24",square)
    assert opposite["W"] == {"13":1}
    signed = test("123","u",[("1","u",2),("2","u",-1),("3","u",3),("1","3",Q(1,2))])
    assert signed["W"] == {"12":Q(-1,2),"13":2,"23":Q(-3,4)}
    return dict(tree=a, square=cycle, opposite=opposite, complete=clique,
                complete_five=test(four,"u",complete(four+"u")), signed=signed,
                weighted=test(four,"uvw",[("1","u",2),("2","u",Q(1,3)),
                    ("u","v",3),("v","w",2),("w","3",4),("4","w",5),("2","v",1)]))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    print(json.dumps(run(), default=str, indent=2))
