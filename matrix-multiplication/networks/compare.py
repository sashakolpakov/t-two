"""Finite, exact product count and term-energy comparisons. No GPU.

The external mathematical input is the rank-seven lower bound 200/9
for the real 2x2 coefficient functional in Xie et al., arXiv:2609.26077.
Only pure recursive tensor substitutions down to common leaves are covered.
"""
from fractions import Fraction as Q
from math import sqrt
import json
import heavy


def trial(i):
    t=2**i
    d=2*i+1
    q=2*t*t
    assert q==2**d
    points=sum(a*(t-1)**j for j,a in enumerate([16,168,372,312,114,18,1]))
    s7=Q(200,9)**d
    data=heavy.circuit(t,8)
    assert points*8**3==data["products"]
    results=[]
    for m in range(1,t,2):
        # All ordinary signs have fixed sum. The integer Gram evaluation
        # depends on their multiplicities, independent of the labeling.
        w=heavy.medium(t,m)
        value=heavy.term_energy(w,heavy.alias_sign,exact=True)
        results.append((value,m))
    energy,m=min(results)
    beats=(energy<s7 and points<7**d)
    assert beats == (3<=i<=6)
    n=q*8
    def optimum(k,charge):
        best=k*k*(2*k-1)
        if k>1:
            best=min(best,7*optimum(k//2,charge)+charge*(k//2)**2)
        return best
    return dict(t=t,q=q,order=n,m=m,grid=points,rank7=7**d,
                Phi=str(energy),Phi7_floor=str(s7),rms=sqrt(energy/q**3),
                rms7_floor=sqrt(s7/q**3),unit_rms=sqrt(results[0][0]/q**3),
                grid_ops=data["cost_m_above_one"] if m>1 else data["original_cost"],
                stopped_strassen={str(c):optimum(n,c) for c in (12,15,18)},beats_both=beats)


if __name__=="__main__":
    assert __debug__
    print(json.dumps([trial(i) for i in range(2,8)],indent=2))
