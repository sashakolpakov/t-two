"""Check padded-order arithmetic bounds against recursively tiled Strassen families."""
from csv import DictReader
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path

from path_prices import steps

HERE = Path(__file__).resolve().parent
DIGEST = "ceae1fa63b033102aa4b38a2fe353f81a4ec842eb26cc2364a6343422fef4863"
# Basis points saved in total, from each threshold onward, with no upper cutoff.
START = (512,1024,2048,4096,6144,8192,12288)
SAVINGS = {
    (1,6):(1227,1559,1715,1914,2095,2262,2557),
    (1,5):(852,1194,1354,1560,1749,1922,2230),
    (1,4):(342,697,864,1080,1279,1462,1787),
    (2,6):(706,985,1126,1360,1821,2049,2271),
    (2,5):(305,593,738,982,1462,1700,1931),
    (2,4):(0,62,212,468,975,1227,1471),
}


def table():
    path = HERE/"selected-pairs.tsv"
    assert sha256(path.read_bytes()).hexdigest()==DIGEST
    with path.open() as stream:
        rows = DictReader(stream,delimiter="\t")
        result = {}
        for w,field in enumerate(("real","complex"),1):
            result[w] = {}
            for n in range(256,16385):
                t = next(rows)
                assert (t["field"],int(t["order"]))==(field,n)
                a,b = int(t["linear"]),int(t["products"])
                assert a>0 and b>0 and t["recipe"]
                result[w][n] = a+b
        assert next(rows,None) is None
    # Cover every upper threshold through 4*(threshold-1) before invoking
    # the rank-48 induction. Only independent, full square steps are used.
    menu = {(d,r,a) for d,r,a,*_ in steps(closing=True,gauge=True) if d<=64}
    assert min(d for d,_,_ in menu)>=2
    for w,bills in result.items():
        for n in range(16385,4*(START[-1]-1)+1):
            bills[n] = min(r*bills[m]+w*a*m*m for d,r,a in menu
                           for m in [(n+d-1)//d])
        assert len(bills)==4*(START[-1]-1)-255
    return result


def proof():
    # p=160/57, p-2=46/57, 3-p=11/57.
    assert 2**160<7**57
    assert F(4*4097-3,4097)**160>F(489,10)**57
    assert 4097**46>800**57
    counts = table()
    for (w,c),cuts in SAVINGS.items():
        b = 2*(2*w-1)
        q = F(46*w*(c-1),11*b)
        # gamma^57 from the minimum of (b*x+w*(c-1))/x^(p-2).
        g = (b*q+w*(c-1))**57/q**46
        assert g>(3*w)**57 and 1<q<512
        assert q<=F(6*w*(c-1),b)
        assert all(0<=i<=j for i,j in zip(cuts,cuts[1:])) and cuts[-1]<=2600
        # From n=49149, ceil(n/4) >= 12288, so all thresholds can propagate.
        assert (4*(START[-1]-1)+1+3)//4 == START[-1] >= 4097
        assert F(74,100)*(3*F(9,10)*800+32*c)>=410
        # Exact comparisons of all 57th powers, with no floating estimates.
        smallest = [None]*len(cuts)
        for n,a in counts[w].items():
            if n<START[0]:
                continue
            j = sum(n>=v for v in START)-1
            if not cuts[j]:
                continue
            h = 10000-cuts[j]
            lhs = (10000*a+h*c*w*n*n)**57*g.denominator
            rhs = h**57*n**160*g.numerator
            assert lhs<=rhs,(w,c,n)
            if smallest[j] is None or lhs*smallest[j][1]>rhs*smallest[j][0]:
                smallest[j] = lhs,rhs,n
        print("real" if w==1 else "complex",3*c,"block additions per split",
              "verified basis points",cuts,"closest in each interval",
              [v[2] if v else None for v in smallest])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    proof()
