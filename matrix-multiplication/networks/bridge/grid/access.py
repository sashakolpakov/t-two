"""Logical FP32 data references of the two fused schedules at width 2048.

Count source-level loads and stores, including repeated references. Exclude
map coefficients, addresses, registers and shared memory. This is neither a
hardware counter nor a communication bound. --rebuild requires NumPy.
"""
import argparse
import csv
from fractions import Fraction
from pathlib import Path
import sys

import audit_grid as ag
import signed
import signed_fused
import sparse_control

HERE=Path(__file__).resolve().parent
# Distinct heights of the three arrays do not determine the number of reads.
# Regenerate each incidence and row count with: python3 access.py --rebuild
INCIDENCES=(60519016,60519016,60519016)
PROJECTED=3420706
LAYOUT=2*512**2
MAPS=(22512620,22739840,18505618)


def dimensions():
    import numpy as np
    import stream
    p=stream.plan(16)
    layers=p['layers']
    edges=[sum(int(np.count_nonzero(s[i])) for s in p['slabs']) for i in (0,1)]
    edges.append(sum(len(s[3].col) for s in p['slabs']))
    assert tuple(edges)==INCIDENCES
    assert layers[2][0].n==sum(s[3].rows for s in p['slabs'])==PROJECTED
    assert p['Q']==512 and p['R']==31969861
    return tuple(sum(v.rows+len(v.col) for v in slot) for slot in layers)


def grid(count):
    a,b,d=[count[k] for k in ('active_a','active_b','outputs')]
    r=count['weighted']['gates_per_path']
    assert r==31969861
    x,y,z=INCIDENCES
    alpha,beta,gamma=MAPS
    return dict(inputs=a*(LAYOUT+alpha)+b*(LAYOUT+beta),
                last=a*x+b*y+d*r,project=d*(z+PROJECTED),outer=d*(LAYOUT+gamma))


def tree(count):
    ab=count['active_a']+count['active_b']
    d=count['outputs']
    assert sum(map(len,signed.LEFT))==sum(map(len,signed.RIGHT))==sum(map(len,signed.OUT))==12
    impl=signed_fused if d==1 else sparse_control
    layers,_=impl.schedule(2048,count['depth'])
    nodes=1
    prepare=recover=0
    for step,side,_ in layers:
        # A streamed gate reads only its participating inputs, and accumulates
        # eight of its twelve quadrant contributions into existing outputs.
        reads,writes=(12,7) if step==0 else (4**step,7**step)
        output=(12+8+12,12+4,7*12+16)[step]
        prepare+=nodes*side**2*ab*(reads+writes)
        recover+=nodes*side**2*d*output
        nodes*=7**(step or 1)
    assert nodes==7**7 and layers[-1][1]==16
    return dict(inputs=prepare,last=nodes*16**2*(ab+d),project=0,outer=recover)


def cycle(q):
    count=ag.counts(16,16,4)
    L=2048
    u=4
    r=count['weighted']['gates_per_path']
    # Cycle with two edges per input row and column, q >= 3.
    assert q>=3
    prices=[q*L**2*(8*L*Fraction(7,8)**j-3+Fraction(35,3)*(Fraction(7,4)**j-1))
            for j in range(12)]
    w=q*u**2*(8*r*u+2*count['alpha']+2*count['beta']+3*(count['gamma']-r))
    assert min(prices)==prices[8]
    for m,v in [('direct',prices[0]),('signed',prices[8]),('weighted',w)]:
        assert 16*v==q*count[m]['ops']
    assert 8*3*q*r*u**2*16==q*196422825984


def rows():
    for q in (3,4,16,24,32,128):
        cycle(q)
    for q in (1,16):
        count=ag.counts(q,16,4)
        for method,model,unit in [('weighted',grid,4*4**2),('signed',tree,4)]:
            data={k:unit*v for k,v in model(count).items()}
            total=sum(data.values())
            ops=count[method]['ops']
            yield dict(q=q,method=method,**data,bytes=total,ops=ops,
                       ops_per_byte=ops/total)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rebuild',action='store_true')
    args=p.parse_args()
    if not __debug__:
        p.error('Enable assertions')
    if args.rebuild:
        assert dimensions()==MAPS
    data=list(rows())
    w=csv.DictWriter(sys.stdout,fieldnames=list(data[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(data)
