"""Rational certificates for large classical leaves and independent stopping.

Run with Python -B -S retained_wide.py. The output is deterministic.
F bounds any tree with contracted lengths at least m at classical stops.
The piecewise upper proof is in the accompanying paper.
"""
from fractions import Fraction as Q
import json

import lift_orbits

L = Q(7,4)
FLOOR = 256
# Narrow batched prices at 18 and 20, including repeated closing gates.
BATCH = {18:22187,20:29111}
ORDERS = (18,20,28,30)


def lower(y,m=FLOOR):
    """Minimize the cost per output over continuous, exactly halved widths."""
    assert m>=4 and y>0
    best = 2*max(y,m)-1
    for j in range(1,y.bit_length()+2):
        length = Q(y,2**j)
        best = min(best,L**j*(2*max(length,m)-1))
        if length<=m:
            return best
    raise AssertionError


def upper(b,k,outer,terms,repeated):
    """Upper envelope, including the charge 6(bk)^2 for outer doublings."""
    # For even integer k, ceil(k/32) <= k/32 + 15/16.
    # Shared case applies the last Strassen split by materializing
    # all its linear forms and using ordinary h-dot products.
    dots = (Q(117,64)*k+Q(139,32) if repeated else Q(7,4)*k+Q(11,4))
    # [9216,10240) uses no outer doubling. Higher orders start
    # from [10240,20480), allowing b=20,28,30.
    return k*k*(outer+terms*dots+(0 if b==18 else 6*b*b))


def actual(b,k,outer,terms,repeated=True):
    assert k>=512 and not k%2
    h = k//2
    child = (14*h+10*((k+31)//32)+8 if repeated else 7*(2*h-1)+18)
    return outer*k*k+terms*child*h*h


def segment(b,q,outer,terms):
    k = Q(q,b)+2
    assert k>=512
    bill = lower(q)*q*q
    panel,shared = (1-upper(b,k,outer,terms,trial)/bill for trial in (True,False))
    # Seven h-by-h outputs per term still accumulate into zero.
    shared_with_init = shared - Q(7,4)*terms*k*k/bill
    return panel,shared,shared_with_init


def exact_pair(b,outer,terms):
    n = 512*b
    total = actual(b,512,outer,terms)
    cost = lower(n)*n*n
    assert cost==7**5*(n//32)**2*(n//16-1)
    assert total=={18:750374354944,20:988736651264}[b]
    # Compare against six full Strassen levels, with a shorter
    # contracted length and the standard 18 additions at each split.
    six = 7**6*(n//64)**2*(n//32-1)+6*(7**6-4**6)*(n//64)**2
    return dict(order=n,operations=total,free_maps=int(cost),
                base_saving=str(1-total/cost),all_doublings=str(1-(total+6*n*n)/cost),
                six_splits=six,beats_six=(total<six))


def verify():
    assert lower(14324)==lower(16384)==511*L**6
    checkpoints = {18:(9216,10240),20:(10240,14324),
                   28:(14324,15360),30:(15360,16384,20480)}
    entries = {}
    boxes = []
    samples = []
    for b in ORDERS:
        cert = lift_orbits.verify(b)
        R = cert["terms"]
        outer = BATCH.get(b,cert["outer"])
        assert cert["outer"]<=outer<=8*R
        entries[b] = dict(**cert,charged=outer)
        if b in BATCH:
            samples.append(exact_pair(b,outer,R))
        for q in checkpoints[b]:
            a,c,init = segment(b,q,outer,R)
            if b==18:
                assert a>=Q(505,10000) and c>=Q(922,10000)
                assert init>=Q(904,10000)
            else:
                assert a>=Q(813,10000) and c>=Q(1215,10000)
                assert init>=Q(1199,10000)
            boxes.append(dict(b=b,q=q,register=str(a),shared=str(c),
                              shared_with_init=str(init)))
    assert all(not r["beats_six"] for r in samples)
    return dict(checks=entries,checkpoints=boxes,samples=samples)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    print(json.dumps(verify(),sort_keys=True,indent=2))
