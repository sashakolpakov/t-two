"""CPU-only check of the emitted W16 tables in the measured configuration."""
from hashlib import sha256
import sys

import numpy as np
import test_wires as test
import stream
import dense
import input_tiling
import output_tiling
import locality
import tiled_check


def tables():
    idx=locality.batches(np)
    w=np.array(stream.heavy.medium(16,3),dtype='i')
    meta,live,terms=dense.syntax(np,stream,16,w)
    lengths=terms[...,0]
    assert set(np.unique(lengths))=={0,16,17,18}
    live_counts=live.sum(axis=1)[np.abs(meta[:,0])-1]
    # Decode every slot, including all 3,091 inactive prefixes.
    h=np.arange(18**4).reshape((6,3)*4).transpose(0,2,4,6,1,3,5,7).reshape(idx.shape)
    assert np.array_equal(live_counts[h]==0,idx<0)
    assert live_counts[h].sum()==31969861
    assert lengths.sum(axis=(1,2))[np.abs(meta[:,0])-1].sum()==60519016
    # Reconstruct old and new positions by digit arithmetic independently.
    d=np.array(stream.digits(h.flatten(),4,18))
    coarse=d//np.array([[3],[2],[2],[2]])
    fine=d%np.array([[3],[2],[2],[2]])
    addresses=np.ravel_multi_index(tuple(np.vstack([coarse,fine])),(6,9,9,9,3,2,2,2))
    mask=(idx>=0).ravel()
    assert np.array_equal(idx.ravel()[mask],addresses[mask].argsort().argsort())
    hashes=[sha256(idx).hexdigest()]
    print('prefixes',hashes[-1])
    plan=stream.plan(16)
    before=test.trace(plan)
    calls,info=input_tiling.inputs(test.Host,np,plan,before)
    hashes.insert(0,info['table_sha256'])
    print('inputs',hashes[0])
    for side,(raw,new) in enumerate(zip(test.stacks(before),test.stacks(calls),strict=True)):
        fn,grid,block,args=new[-1]
        x,y,packed,runs,n,pitch=args
        assert fn.name=='tiled_stars' and info['run']==8
        rows=np.arange(n,dtype='i')
        dest=runs[rows//8]*8+rows%8
        assert np.array_equal(np.sort(dest),rows)
        table=np.empty_like(packed)
        table[dest]=packed
        new[-1]=(test.Host.RawKernel('','gather_stars'),grid,block,(x,y,table,n,pitch))
        for member in (0,31):
            test.check_stack(raw,new,info['slots'][side],member,side)
    step=plan['layers'][2][0]
    output_tiling.check(np,step,'local',16)
    d=sha256()
    for col in output_tiling.prepare(np,step,'local',16):
        d.update(col)
    hashes.append(d.hexdigest())
    print('output',hashes[-1])
    output_tiling.check_terminal(np,plan)
    tail,n=output_tiling.digit_tables(np,plan)
    d=sha256()
    for _,a,b in tail:
        d.update(a)
        d.update(b)
    hashes.append(d.hexdigest())
    print('pivots',n,hashes[-1])
    assert tuple(hashes)==tiled_check.TABLES and n==tiled_check.PIVOTS
    steps=plan['layers'][2][3:]
    assert sum(s.rows for s in steps[:-1])-n==tiled_check.PRIVATE
    old_refs=sum(len(s.col)+s.rows for s in steps)+2*512**2
    new_refs=sum(len(a)+int(np.count_nonzero(a))+int(np.count_nonzero(b[:,0]))
                 for _,a,b in tail)
    assert (old_refs-new_refs)*48*16*4==tiled_check.SAVED
    print('All four table digests and the FP32 traffic reduction agree.')


if __name__=='__main__':
    if not __debug__:
        sys.exit('Enable assertions')
    tables()
