"""Check the factored warp addressing against the paper's original forms.

No CUDA required. Explicitly compare every projected coefficient evaluation
on small grids and count all point and Z incidences on the selected grid.
"""
import numpy as np
import dense
import stream
from test_stream import points, reference_forms, csr


def small(t,m):
    p=dense.plan(np,stream,t,m)
    w=np.array([-m,-m,m]+[1]*((t-1+m)//2)+[-1]*((t-1-m)//2))
    q=p['q']
    d=t+2
    rng=np.random.default_rng(20261222+t)
    actual=points(t)
    meta=p['meta']
    h=np.abs(meta[:,0])-1
    head,tail=np.nonzero(p['live'][h])
    digits=stream.digits(head,4,d)+stream.digits(tail,2,d)
    np.testing.assert_array_equal(actual,np.stack(digits))
    for s,bank in enumerate(p['layers']):
        sample=rng.integers(-3,4,size=(q,q)).astype(float)
        expected=reference_forms(t,s,sample,actual,w)
        v=sample.ravel()[p['coords'][s]]
        for op in (reversed(bank) if s==2 else bank):
            v=csr(op,v,transpose=s==2)
        a,b=p['lookups'][2*s:2*s+2]
        if s!=2:
            lhs=a[meta[head,1+2*s]*d*d+tail]
            rhs=b[meta[head,2+2*s]*d*d+tail]
            assert np.all((lhs>0)|(rhs>0))
            stars=np.r_[0.,v]
            got=stars[lhs]+stars[rhs]
        else:
            # Read the output adjoint backwards, using each signed edge.
            full=np.zeros((len(meta),d*d))
            for mode,lookup in enumerate((a,b)):
                y=lookup.reshape(-1,d)
                block=p['cols'][h,mode]
                rows,j,k=np.nonzero(np.arange(1,d+1)<=block[:,:,:1])
                edge=block[rows,j,k+1]
                assert np.all(y[rows,j]>0)
                signs=np.sign(edge)*np.sign(meta[rows,0])
                np.add.at(full,(rows,np.abs(edge)-1),signs*v[y[rows,j]-1])
            assert np.all(full[p['live'][h]==0]==0)
            got=full[head,tail]
        np.testing.assert_allclose(got,expected,rtol=2e-13,atol=1e-10)
    print(f't={t}, m={m}, independent forms agree at {len(head):,} live points')


def selected():
    spec,c=dense.choice()
    t,m=spec['t'],spec['m']
    assert (t,m)==(32,5)
    w=np.array([-5,-5,5]+[1]*18+[-1]*13)
    meta,live,cols=dense.syntax(np,stream,t,w)
    freq=np.bincount(np.abs(meta[:,0])-1)
    gates=freq @ live.sum(1)
    stars=freq @ (cols[:,:,:,0]>0).sum((1,2))
    edges=freq @ cols[:,:,:,0].sum((1,2))
    assert gates==c['weighted']['gates_per_path']==1517767301
    assert stars==87149634 and edges==2948384968
    assert edges-stars>0 and edges-gates>0
    assert all(int(meta[:,j].max())==(t+2)**3-1 for j in range(1,5))
    print(f't={t}, m={m}, selected {gates:,} points, {stars:,} Z sums, {edges:,} signed incidences')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    small(4,3)
    small(6,5)
    selected()
