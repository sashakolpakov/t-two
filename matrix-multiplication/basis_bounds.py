"""Uniform arithmetic guarantees with a shared horizontal change of basis.

Run with python3 -B -S basis_bounds.py. The checker is exact. All tiled
leaves charge the first addition into zero and the unused shuffle halves.
Counts concern arithmetic. No data-transfer or timing claims.
"""
import json
from fractions import Fraction as Q
import lift_orbits
import retained_wide

# Endpoints where the base, lower envelope, or padding envelope changes.
PIECES = {16:(8192,9216), 18:(9216,10240), 20:(10240,14324),
          28:(14324,15360), 30:(15360,16224), 32:(16224,16320,16384,20480)}
BATCHED = {16:16457,18:22187,20:29111}
GUARANTEE = {16:203,18:676,20:1036,28:1383,30:1061,32:1036}


def height(q):
    j = Q(7,4)
    value = min(j**5*(Q(q,16)-1), j**6*max(511,Q(q,32)-1))
    assert value == retained_wide.lower(q)
    return value


def actual(b,k,r,gates,rank):
    """r exterior binary splits, then one raw-basis lift at side bk."""
    assert k%2==0 and k>=512 and r>=0
    h = k//2
    base = (gates+2*b*b)*k*k + rank*h*h*(14*h+6*((h+15)//16)+8)
    return 7**r*base+6*(7**r-4**r)*(b*k)**2


def segment(b,q,gates,rank):
    strict = b in (16,18)
    # In these two initial intervals q is integral, with no outside levels.
    K = max(512,Q(q-strict,b)+2)
    # b=32 may pad the entire interval starting at q=16224 to 16384.
    assert K*b <= Q(512,507)*q
    numer = K*K*(gates+(2 if strict else 8)*b*b+
                 rank*(Q(115,64)*K+Q(109,32)))
    return 1-numer/(q*q*height(q))


def proof():
    checks = []
    examples = {}
    certificates = {}
    for b,points in PIECES.items():
        cert = lift_orbits.verify(b)
        rank = cert["terms"]
        gates = BATCHED.get(b,cert["outer"])
        assert gates >= cert["outer"]
        certificates[b] = dict(**cert,charged=gates)
        for q in points:
            saving = segment(b,q,gates,rank)
            assert saving >= Q(GUARANTEE[b],10000)
            checks.append(dict(b=b,q=q,guaranteed=str(saving)))
        if b in BATCHED:
            examples[b*512] = actual(b,512,0,gates,rank)
    assert examples == {8192:544398901248,9216:737843871744,10240:972211093504}
    assert (rank,gates)==(14186,101979)
    contraction = Q(rank,7**5)
    extra = Q(gates,rank-32**2)*Q(512,507)**2/height(10240)
    assert extra<Q(754,1000000)
    ceiling = Q(8964,10000)+extra
    assert 1-contraction*ceiling >= Q(2427,10000)
    return dict(checkpoints=checks,orders=certificates,natural_orders=examples,
                contraction=str(contraction),extra=str(extra),
                saving_from_327680=str(1-contraction*ceiling))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    print(json.dumps(proof(),indent=2,sort_keys=True))
