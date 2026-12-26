"""Certify uniform operation savings for weighted grids with a choice of outer split."""
from bisect import bisect_left
from fractions import Fraction
from hashlib import sha256
import json

import heavy
from cycle_bound import N, cost, reference, shifted


UPPER = 7527


def weighted(t,k):
    """R products of k-square blocks, all three maps, scales and transpose."""
    z = t-1
    r = 16+168*z+372*z**2+312*z**3+114*z**4+18*z**5+z**6
    h = 104*z+364*z**2+376*z**3+146*z**4+22*z**5+z**6
    linear = h + 4*z*(2+20*z+17*z**2+4*z**3) - 2*z*z*((z+2)**2-2)
    extra = 28+300*z+344*z**2+120*z**3+8*z**4
    price = k*k*(2*k*r+3*linear-4*t**4+extra)
    return price,r*k**3


def finite():
    cores = {}
    for t in range(20,49):
        for k in range(4,17):
            s = 2*t*t*k
            entry = (*weighted(t,k),t,k)
            check = heavy.circuit(t,k)
            assert entry[:2]==(check["cost_m_above_one"],check["products"])
            if s not in cores or entry<cores[s]:
                cores[s] = entry
    sides = sorted(cores)
    bills = {}
    for n in range(N,4*(N-1)+1):
        i = bisect_left(sides,n)
        assert 4<=i<=len(sides)-4
        base = min(cost(n,s,cores[s]) for s in sides[i-4:i+4])
        m = (n+1)//2
        plan = (base[0],0,base[2:])
        if m in bills:
            child = bills[m]
            assert child[1]==0
            plan = min(plan,(7*child[0]+18*m*m,1,child[2]))
        bills[n] = plan
        yield n,plan


def proof():
    maxima = {c:[(0,0),(0,0)] for c in (6,5,4)}
    digest = sha256()
    splits = count = 0
    bills = {}
    for n,(u,split,core) in finite():
        count += 1
        splits += split
        s,t,k = core
        assert s==2*t*t*k
        bills[n] = dict(price=u,binary=split,core=s,t=t,k=k)
        digest.update(f"{n},{u},{split},{s},{t},{k}\n".encode("ascii"))
        for c,peaks in maxima.items():
            h,_ = reference(n,c)
            d,_ = shifted(n-1,c)
            peaks[0] = max(peaks[0],(u/h,n))
            peaks[1] = max(peaks[1],(Fraction(16*u+205*n*n,16)/d,n))
    assert count == 24573
    out = {}
    for c,peaks in maxima.items():
        bounds = [10000-int(10000*(1-r)) for r,_ in peaks]
        assert 48*bounds[1] <= 49*bounds[0] and 16*c*bounds[0] <= 205*10000
        out[3*c] = [dict(order=n,ratio=str(r),upper_basis_points=limit,**bills[n])
                    for (r,n),limit in zip(peaks,bounds)]
    assert out[18][0]["upper_basis_points"]==UPPER
    return dict(orders=count,first=N,last=4*(N-1),binary_choices=splits,
                plans_sha256=digest.hexdigest(),peaks=out)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    print(json.dumps(proof(),sort_keys=True,indent=2))
