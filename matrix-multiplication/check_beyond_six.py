"""Check the trilinear identities with integer arrays, including mixed maps."""
from itertools import product
from math import prod
import numpy as np

import beyond_six as b


def section(t,center,omitted,s):
    active = sorted({0,1,2}-{omitted})
    if center=="-":
        m = t+2
        weights = np.array([(-1)**i for i in range(m)])
        r,h = active
        a = np.zeros((m,t),dtype=int)
        for j,v in enumerate(sorted(set(range(m))-{r,h})):
            if s==r:
                a[v,j],a[h,j] = 1,-weights[v]*weights[h]
            else:
                a[v,j],a[r,j] = weights[v],-weights[r]
    else:
        center = int(center)
        assert center in active
        m = t+1
        weights = np.ones(m,dtype=int)
        partner, = set(active)-{center}
        zero = sorted({0,1,2}-{center}).index(partner)
        a = np.delete(np.eye(m,dtype=int),zero,axis=1)
        if s==center:
            a[zero,:] = -1
    return a,weights


def check_one_label():
    for t in (2,4,18,26):
        for center in "-012":
            for h in range(3):
                if str(h)==center:
                    continue
                (a,w),(bmat,v) = [section(t,center,h,s) for s in range(3) if s!=h]
                assert np.array_equal(v,w)
                assert np.array_equal(a.T@(w[:,None]*bmat),np.eye(t))
                if center=="-":
                    assert w.sum()==0 and not np.any(w@a) and not np.any(w@bmat)
                else:
                    assert not np.any(w@section(t,center,h,int(center))[0])


def contraction(name,seed):
    """Use an independent random matrix per row and slot on the larger grids."""
    rng = np.random.default_rng(seed)
    centers,rows = b.GRIDS[name]
    digits = b.validate(name)
    dims = tuple(4 if c=="-" else 3 for c in centers)
    sums = [np.zeros(dims,dtype=np.int64) for _ in range(3)]
    lives = [np.zeros(dims,dtype=bool) for _ in range(3)]
    data = {}
    expected = 0
    for i,row in enumerate(rows):
        original = []
        for s in range(3):
            shape = tuple(2**digits[h] for h in b.cycle.ORDER[s])
            key = (s,b.block(name,i,s) if name=="6-cycle" or seed%2 else i)
            if key not in data:
                data[key] = rng.integers(-2,3,size=shape,dtype=np.int64)
            original.append(data[key])
            x = data[key].reshape((2,)*sum(digits[h] for h in b.cycle.ORDER[s]))
            labels = []
            for h in b.cycle.ORDER[s]:
                for j in b.axis_order(name,i,h):
                    x = np.tensordot(x,section(2,centers[j],h,s)[0],axes=([0],[1]))
                    labels.append(j)
            assert len(set(labels))==len(labels)
            view = tuple(1 if row[s]>>j&1 else d for j,d in enumerate(dims))
            x = x.transpose(np.argsort(labels)).reshape(view)
            sums[s] += (b.cycle.sign(i,s) if name=="6-cycle" else 1)*x
            # Structural support only. Cancellations in a sample do not prune it.
            live = np.ones(view,dtype=bool)
            for j in labels:
                h, = [h for h in range(3) if row[h]>>j&1]
                nz = np.any(section(2,centers[j],h,s)[0],axis=1)
                live &= nz.reshape((1,)*j+(-1,)+(1,)*(len(dims)-1-j))
            lives[s] |= live
        a,y,z = original
        expected += int(((a@y)*z).sum())
    grid = prod(sums)
    for j,c in enumerate(centers):
        if c=="-":
            grid *= np.array([1,-1,1,-1]).reshape((1,)*j+(4,)+(1,)*(len(dims)-1-j))
    assert int(grid.sum())==expected
    assert np.count_nonzero(lives[0]&lives[1]&lives[2])==b.maps(name,2)[0]


def check_deletions():
    rows = b.weighted_sections.ROWS[29]
    hits = [[sum(1<<i for i,x in enumerate(col) if not x&m)
             for m in range(512) if m.bit_count()<=4] for col in zip(*rows)]
    valid = [(i,j) for i,j in b.combinations(range(29),2)
             if all(any(not (mask&~((1<<i)|(1<<j))) for mask in part) for part in hits)]
    assert len(valid)==10 and (12,13) in valid


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    check_one_label()
    check_deletions()
    assert b.seven_obstruction()==20790
    for name in b.GRIDS:
        for seed in (56,57):
            contraction(name,seed)
        print(name,"covers",b.cover_numbers(name),"points at t=2",b.maps(name,2)[0])
