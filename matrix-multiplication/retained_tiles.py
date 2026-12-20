"""Integer checks for retained-tiles.md, including the all-order tail."""
import csv
from fractions import Fraction as F
from pathlib import Path

from path_prices import steps

HERE = Path(__file__).resolve().parent
M = 1024
A,B,D = 8303856368,603217200,1656363972
C = 53


def direct(k):
    return k*k*(A+B*(2*k-1))


def bound():
    menu = steps(closing=True,gauge=True)
    assert len(menu)==179
    for d,r,a,e,q,z in menu:
        assert d>=2 and r>=d*d and 0<=z<=a<=C*(r-d*d)
        assert 4*e*q<=r
    assert (2,7,15) in [row[:3] for row in menu]
    # Rectangular step. If x=ceil(b/3), then b<=3x, y<=2x.
    assert C*(15-9)>=22*2+36
    assert C>=5
    for k0 in (62,63):
        values = []
        for k in range(k0,k0+8,2):
            h = (k+1)//2
            values.append(direct(k)-7*direct(h)-30*(M*h)**2)
        diffs = []
        while values:
            diffs.append(values[0])
            values = [y-x for x,y in zip(values,values[1:])]
        assert min(diffs)>0
        print("Newton coefficients at",k0,diffs)
    for cap,percent in [(4,F(131,1000)),(61,F(2034,100000))]:
        for k in range(1,cap+1):
            assert D*k*k>=percent*(direct(k)+2*C*(M*k)**2)
        print("stream stop cap",cap,"fraction",float(percent))
    # Base bills including three real contractions for the complex case.
    with (HERE/"joint-savings.tsv").open() as file:
        bills = [row for row in csv.DictReader(file,delimiter="\t") if row["order"]=="4096"]
    assert len(bills)==2 and {x["field"] for x in bills}=={"real","complex"}
    delta = F(3574,100000)
    for row in bills:
        assert row["separate_choice"]=="cycle/16/8/0/1/1/1"
        w = 1 if row["field"]=="real" else 2
        r = int(row["control_products"])
        l = int(row["control"])-r
        t,s = int(row["separate_linear"]),int(row["separate_products"])
        margin = C*w*4096**2
        assert l-t>=delta*(l+margin)
        assert r-s>=delta*(r+margin)
        assert r-s>=F(60985,1000000)*r
        for n in (4096,8192,16384):
            print(row["field"],n,"equal price %",float(100*F(l+r-t-s,l+r)))
            extra = 15*w*n*n
            l,r,t,s = 7*l+extra,7*r,7*t+extra,7*s
    # Worst padded ratio at the left endpoint after upper bounding ceil(n/b).
    n = 2048
    m = F(n+7,8)
    real = 1-(686*m**3+1133*m*m)/((2*n-1)*n*n)
    m = F(n+3,4)
    cmplx = 1-(294*m**3+593*m*m)/(6*n**3+2*n*n)
    assert real>=F(318,1000) and cmplx>=F(228,1000)
    print("all n >= 2048, classical gaps",float(real),float(cmplx))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    bound()
