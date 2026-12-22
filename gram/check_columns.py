"""Exact auxiliary checks for the real four-row skew identity."""
from itertools import combinations, permutations, product
from collections import Counter

import numpy as np


def skew(i,j):
    k=np.zeros((4,4),dtype=np.int64)
    k[i,j],k[j,i]=1,-1
    return k


def projection(c):
    x,y,z=c[0,1]-c[2,3],c[0,2]+c[1,3],c[0,3]-c[1,2]
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])


def bound(k):
    return max(6,min((9*k+1)//2,4*k+1))


def verify():
    basis=[skew(i,j) for i,j in combinations(range(4),2)]
    g=sum(np.kron(c,c) for c in basis)
    for i,j in product(range(4),repeat=2):
        x=np.zeros((4,4),dtype=int)
        x[i,j]=1
        assert np.array_equal((g@x.ravel()).reshape(4,4),x.trace()*np.eye(4)-x.T)
    assert not projection(skew(0,1)+skew(2,3)).any()
    assert not projection(skew(0,2)-skew(1,3)).any()
    assert not projection(skew(0,3)+skew(1,2)).any()
    g=sum(np.kron(projection(c),c) for c in basis)
    eye=np.eye(12,dtype=int)
    assert not ((g+eye)@(g-2*eye)).any() and g.trace()==0
    assert [bound(k) for k in range(1,5)]==[6,9,13,17]
    costs=Counter()
    for perm in permutations(range(4)):
        q=np.eye(4,dtype=int)[list(perm)]
        s=q+q.T
        assert np.array_equal(s@np.ones(4),2*np.ones(4))
        if np.array_equal(s,2*np.eye(4)):
            assert perm==tuple(range(4))
            continue
        # Dimension of the fixed space equals the number of cycles.
        unseen=set(range(4))
        d=0
        while unseen:
            i=min(unseen)
            d+=1
            while i in unseen:
                unseen.remove(i)
                i=perm[i]
        # The four-cycle also has an alternating invariant line.
        if d==1:
            assert np.array_equal(s@s@s,4*s)
            assert s.trace()==0 and (s@s).trace()==8
            costs[2*bound(1)+bound(2)]+=1
        else:
            costs[bound(d)+bound(4-d)]+=1
    assert costs=={18:11,19:6,21:6}
    print("23 nonidentity column permutations excluded at 17 products")
    print("Splitting bounds:",dict(costs))
    h=np.array([[(-1)**((i&j).bit_count()) for i in range(4)] for j in range(4)])
    assert np.array_equal(h@h.T,4*np.eye(4))
    for i in range(4):
        assert np.array_equal(h[:,np.arange(4)^i],h[:,i,None]*h)
    print("Klein four regular action:",4*bound(1))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify()
