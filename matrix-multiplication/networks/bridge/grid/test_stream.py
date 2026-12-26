"""CPU audit of the streamed weighted maps. Run python3 -B test_stream.py.

Rebuild all live points and normalized digit forms from the ordered pairs
in harmonic §14. Recount the emitted CSR operations, test the adjoints and
compare stream.evaluate with direct products in float64. No GPU imports.
"""
from itertools import product

import numpy as np

import stream


# Rows in lexicographic (column bit, row bit, inner bit) order.
PAIRS = ("03 25 41", "51 03 24", "41 02 35", "02 34 51",
         "40 13 25", "13 24 50", "12 35 40", "50 12 34")
ROWS = [(bits, [tuple(map(int,p)) for p in text.split()])
        for bits,text in zip(product((0,1),repeat=3),PAIRS,strict=True)]
ORDER = ((1,2), (2,0), (1,0))


def points(t):
    """Enumerate the full grid. Retain a point if every slot has a live row."""
    grid = np.indices((t+2,)*6,dtype=np.int16).reshape(6,-1)
    keep = np.ones(grid.shape[1],dtype=bool)
    for s,(a,b) in enumerate(ORDER):
        alive = np.zeros_like(keep)
        for _,pairs in ROWS:
            alive |= np.all(grid[list(pairs[a]+pairs[b])] != s,axis=0)
        keep &= alive
    return grid[:,keep]


def reference_forms(t,s,mat,pt,w):
    """Evaluate the eight tensor products before pruning, sharing or routing."""
    first,second = ORDER[s]
    factors = []
    for omitted in (first,second):
        pivot = 3-omitted-s
        data = np.zeros((t+2,t))
        for i,value in enumerate((omitted,*range(3,t+2))):
            if s < pivot:  # P_i
                data[value,i] = 1
                data[pivot,i] = -w[value]/w[pivot]
            else:          # D_i
                data[value,i] = 1/w[value]
                data[pivot,i] = -1/w[pivot]
        assert np.allclose(w @ data,0)
        factors.append(data)
    result = np.zeros(pt.shape[1])
    blocks = mat.reshape(2,t,t,2,t,t)
    for bits,pairs in ROWS:
        block = blocks[bits[first],:,:,bits[second]]
        p,q = factors
        transformed = np.einsum('ai,bj,ck,dl,ijkl->abcd',p,p,q,q,block,optimize=True)
        sign = -1 if sum(bits)%2 and not bits[s] else 1
        result += sign*transformed[tuple(pt[j] for j in pairs[first]+pairs[second])]
    # Route the magnitude from groups 0,1 through Z and group 2 through B.
    # The sign of the product weight belongs to the transposed Z join.
    if s==1:
        result *= np.prod(np.abs(w[pt[4:]]),axis=0)
    if s==2:
        result *= np.prod(np.abs(w[pt[:4]]),axis=0)*np.prod(np.sign(w[pt]),axis=0)
    return result


def csr(step, values, transpose=False):
    """Multiply via an edge list. The emitted evaluator uses segmented sums."""
    row = np.repeat(np.arange(step.rows),np.diff(step.ptr))
    col = np.abs(step.col)-1
    scale = np.sign(step.col).astype(np.float64)
    if step.scale is not None:
        scale *= step.scale
    if transpose:
        return np.bincount(col,weights=scale*values[row],minlength=step.n)
    return np.bincount(row,weights=scale*values[col],minlength=step.rows)


def check_step(step,rng):
    ptr,col = step.ptr,step.col
    assert ptr[0]==0 and ptr[-1]==len(col) and np.all(np.diff(ptr)>0)
    assert np.all((np.abs(col)>0) & (np.abs(col)<=step.n))
    assert np.all(np.bincount(np.abs(col)-1,minlength=step.n)>0)
    scales = 0
    if step.scale is not None:
        assert step.scale.shape==col.shape
        assert np.all(np.isfinite(step.scale) & (step.scale>0))
        scales = int((step.scale!=1).sum())
    adds = int((np.diff(ptr)-1).sum())
    assert step.ops==adds+scales
    rev = step.reverse()
    assert rev.ops==step.ops+step.rows-step.n
    samples = rng.normal(size=step.rows)
    np.testing.assert_allclose(csr(step,samples,True),csr(rev,samples),rtol=1e-13,atol=1e-12)
    return adds,scales


def audit(p,rng):
    t,q,r = p['t'],p['Q'],p['R']
    assert q==2*t*t
    pt = points(t)
    assert pt.shape==(6,r)
    w = np.array([-3,-3,3]+[1]*((t+2)//2)+[-1]*((t-4)//2),dtype=np.float64)
    assert len(w)==t+2 and w.sum()==0
    signs = np.prod(np.sign(w[pt]),axis=0)
    assert np.any(signs<0) and np.any(signs>0)
    # Independently count binary additions and nonunit scales per leaf position.
    charges = np.array([[sum(pair) for pair in zip(*(check_step(step,rng) for step in bank))]
                        for bank in p['layers']],dtype=np.int64)
    next_offset = start = 0
    for left,right,offset,adj in p['slabs']:
        count = len(left)
        assert next_offset==offset and adj.n==len(right)==count
        for s,idx in enumerate((left,right)):
            assert idx.shape==(count,2)
            assert np.all((idx>=0) & (idx<=p['layers'][s][-1].rows))
            assert np.all(idx.any(axis=1))
            charges[s,0] += np.count_nonzero(idx.all(axis=1))
        charges[2] += check_step(adj,rng)
        got = np.sign(adj.col)
        np.testing.assert_array_equal(got,signs[start:start+count][np.abs(adj.col)-1])
        start += count
        next_offset += adj.rows
    assert start==r and next_offset==p['layers'][2][0].n
    # Recover §16.1 independently. In B some extra operations are lost
    # reusable pairs rather than scales. Each pair has two free ordinary
    # symbols and at least one of the other two symbols is exceptional.
    z = t-1
    def poly(*row):
        return sum(c*z**i for i,c in enumerate(row))
    assert r == poly(16,168,372,312,114,18,1)
    v = poly(0,104,364,376,146,22,1)+4*z*poly(2,20,17,4)-2*z*z*((z+2)**2-2)
    lost = 2*z*z*((z+2)**2-2-z*z)
    np.testing.assert_array_equal(charges[:,0],[v,v+lost,v+r-q*q])
    np.testing.assert_array_equal(charges[:,1],[poly(8,80,68,16),
                                               poly(12,124,140,56,4)-lost,
                                               poly(8,96,136,48,4)])
    np.testing.assert_array_equal(p['maps'],charges.sum(axis=1))
    for s,bank in enumerate(p['layers']):
        sample = rng.integers(-4,5,size=(q,q)).astype(np.float64)
        expected_form = reference_forms(t,s,sample,pt,w)
        loc = p['coords'][s]
        np.testing.assert_array_equal(np.sort(loc),np.arange(q*q))
        v = sample.ravel()[loc]
        for op in (reversed(bank) if s==2 else bank):
            v = csr(op,v,transpose=s==2)
        pieces = []
        for left,right,offset,adj in p['slabs']:
            if s==2:
                pieces.append(csr(adj,v[offset:offset+adj.rows],transpose=True))
            else:
                idx = (left,right)[s]
                pieces.append(np.r_[0.,v][idx].sum(axis=1))
        np.testing.assert_allclose(np.concatenate(pieces),expected_form,rtol=2e-13,atol=1e-10)
    print(f"t={t} points={r} (additions, scales)={charges.tolist()}")


def evaluate(p,rng,groups,leaf):
    """Check every reachable block against an independent inner-index join."""
    width = p['Q']*leaf
    if groups==1:
        left = right = [(0,0)]
    else:
        row,inner,col = [rng.permutation(groups) for _ in range(3)]
        def edges(x,y):
            return sorted((x[i],y[(i+k)%groups]) for i in range(groups) for k in (0,1))
        left,right = edges(row,inner),edges(inner,col)
    a,b = [rng.integers(-3,4,size=(len(keys),width,width)).astype(np.float64)
           for keys in (left,right)]
    # Construct the passes by sorted destinations.
    paths = {}
    for i,(x,h) in enumerate(left):
        for j,(g,y) in enumerate(right):
            if h==g:
                paths.setdefault((x,y),[]).append((i,j))
    dest = sorted(paths)
    passes = [[(*paths[key][k],pos) for pos,key in enumerate(dest) if len(paths[key])>k]
              for k in range(max(map(len,paths.values())))]
    assert list(map(len,passes)) == ([1] if groups==1 else [48,16])
    got = stream.evaluate(p,a,b,passes)
    assert got.shape==(len(dest),width,width) and got.dtype==np.float64
    # Recompute support and values by an independent traversal over h.
    ref = {}
    for h in range(groups):
        for i,(x,g) in enumerate(left):
            if h==g:
                for j,(f,y) in enumerate(right):
                    if h==f:
                        ref[x,y] = ref.get((x,y),0) + a[i]@b[j]
    assert sorted(ref)==dest
    exact = np.stack([ref[key] for key in dest])
    np.testing.assert_array_equal(np.rint(got),exact)
    np.testing.assert_allclose(got,exact,rtol=0,atol=1e-8)
    error = np.max(np.abs(got-exact))
    print(f"  groups={groups} leaf={leaf} checked={got.size} max absolute error={error:.3g}")


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    for t in (4,6):
        p = stream.plan(t)
        rng = np.random.default_rng(20261222+t)
        audit(p,rng)
        evaluate(p,rng,1,2)
        evaluate(p,rng,16,2 if t==4 else 1)


if __name__=='__main__':
    main()
