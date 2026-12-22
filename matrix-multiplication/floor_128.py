"""Exact step-function comparison with large leaves of contracted width >=128.

Uses the already certified order-28, 30, 32 free-origin maps. The maximum
is computed on a real interval, including every right-hand limit.
"""
from fractions import Fraction as Q
import json
from pathlib import Path
from retained_wide import lower

PIECES = [(28,7168,7584),(30,7584,8100),(32,8100,14336)]
LIFTS = {28:(9838,70965),30:(11880,85539),32:(14186,101979)}


def compute():
    cert = json.loads(Path(__file__).with_name("basis-bounds.json").read_bytes())
    for b,(rank,gates) in LIFTS.items():
        earlier = cert["orders"][str(b)]
        assert (earlier["terms"],earlier["outer"])==(rank,gates)
    data = []
    extra = Q(101979,14186-1024)*Q(80,79)**2/lower(7168,128)
    assert extra<Q(11,10000)
    factor = Q(14186,16807)
    for panel,limit,scaled in [(True,879,2292),(False,1109,2486)]:
        parts = []
        for b,lo,hi in PIECES:
            r,g = LIFTS[b]
            starts = {lo} | set(range(2*b*((lo+2*b-1)//(2*b)),hi,2*b))
            checks = []
            for q in sorted(starts):
                # Take the width immediately to the right, even at equality.
                k = max(256,2*(1+q//(2*b)))
                assert Q(b*k,q) <= Q(80,79)
                h = k//2
                repeat = (h+15)//16 if panel else 1
                price = (g+8*b*b)*k*k+r*h*h*(14*h+6*repeat+8)
                below = q*q*lower(q,128)
                gap = 1-price/below
                assert gap>=Q(limit,10000)
                checks.append((gap,q,k))
            worst,q,k = min(checks)
            parts.append(dict(b=b,lo=lo,hi=hi,checks=len(checks),right_of=q,
                              k=k,guarantee=str(worst)))
        assert sum(part["checks"] for part in parts)==115
        assert 1-factor*(1-Q(limit,10000)+Q(11,10000))>=Q(scaled,10000)
        data.append(dict(register_panel=panel,regions=parts,
                         min_bp=limit,scaled_min_bp=scaled))
    return dict(floor=128,start=7168,wrapper=32,scaled_start=7168*32,
                ratio=str(factor),extra_bound=str(extra),schedules=data)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    print(json.dumps(compute(),sort_keys=True,indent=2))
