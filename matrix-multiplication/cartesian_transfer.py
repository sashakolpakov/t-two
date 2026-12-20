"""Place the three-real-product change of coordinates within the tensor maps.

All orders through 130, including every tiled border, against the same
179-step control as the large-order proof. See zero-section.md.
"""
from array import array
from fractions import Fraction
from itertools import product

import hk_maps
import origin_prices
import transported
from path_prices import endpoints
from section_total import ceil
from weighted_cover import Prices,rim_minimum


LIMIT = 130


def gauss():
    """Check the three real products at the input and test directions."""
    for a,b in product(((1,0),(0,1)),repeat=2):
        p,q,r = a[0]*b[0], a[1]*b[1], sum(a)*sum(b)
        for x,y in ((1,0),(0,1)):
            got = p*(x-y)+q*(-x-y)+r*y
            if got!=x*(p-q)+y*(a[0]*b[1]+a[1]*b[0]):
                raise ArithmeticError("three real terms")


def fringe():
    """All coefficients for one binary level with an unpaired row and column.

    The first two row/column labels can be enlarged to k each. The last
    label can be enlarged to any common fringe width. Entries in each
    difference below always have matching shapes.
    """
    unit = [tuple(int(i==j) for j in range(9)) for i in range(9)]
    axes = []
    for slot in range(3):
        t = transported.Tape(4)
        ext,inner = transported.factor(slot,t)
        t.outputs = ext+inner
        axes.append([t.apply([row[i] for i in (0,1,3,4)]) for row in unit])
    for i,j,l in product(range(9),repeat=3):
        A,B,Z = unit[i],unit[j],unit[l]
        a,b,d,S = axes[0][i][:4]
        e,g,h,T = axes[1][j][:4]
        x,y,z,W = axes[2][l][:4]
        got = sum(u*v*w for u,v,w in zip(axes[0][i][4:], axes[1][j][4:],
                                         axes[2][l][4:],strict=True))
        # Exactly one exterior label. The term A[6]*e is reused.
        got += (a*B[2]+b*B[5])*Z[2] + (S*B[2]+d*(B[5]-B[2]))*Z[5]
        t = A[6]*e
        got += (t+A[7]*g)*Z[6] + (A[6]*T+A[7]*h+t)*Z[7]
        got += A[2]*B[6]*x + (A[2]-A[5])*B[7]*y + A[5]*B[6]*z + A[5]*B[7]*W
        # At least two exterior labels use only untouched coordinates.
        got += sum(A[3*r+s]*B[3*s+c]*Z[3*r+c]
                   for r,s,c in product(range(3),repeat=3) if (r,s,c).count(2)>=2)
        if got!=int(i//3==l//3 and i%3==j//3 and j%3==l%3):
            raise ArithmeticError(("transported fringe",i,j,l))
    print("Verified 729 coefficients with the transported fringe.")


def options(n,f):
    for j in range(1,6):
        k = ceil(n,2**j)
        side = 2**j*k
        external = 3*j*side**2//4
        inside = 4*(7**j-4**j)*k*k
        cost = 2*external + 5*side**2 + 3*(inside+7**j*f[k])
        yield cost,f"binary-{j}"
    # Rotate the Cartesian coordinates across the HK maps, then use the
    # three-real formula on each rectangular product.
    x,y,h = ceil(n,3),ceil(n,2),ceil(n,6)
    outer = hk_maps.INPUTS*x*y+hk_maps.OUTPUT*x*x
    inner = f[x]+4*f[h]+x*x
    yield 2*outer+15*(2*x*y+3*x*x+3*inner),"rectangular"
    # Keep the leading square in its changed coordinates and correct
    # each of the three faces at the cost of a vector addition.
    k = n//2
    if k:
        s = 2*k
        whole = (2*n-1)*n*n
        core = (2*s-1)*s*s
        leaf = (2*k-1)*k*k
        faces = 3*k*(n-s)
        cost = 6*k*k+5*n*n+3*(whole-core+faces+12*k*k+7*leaf)
        if cost!=(6*n+2)*n*n-3*(2*k-11)*k*k+3*faces:
            raise ArithmeticError("leading cube")
        yield cost,"leading cube"


def verify():
    gauss()
    transported.coefficients()
    fringe()
    hk_maps.verify()
    before,_,after = origin_prices.menus()
    control = endpoints(origin_prices.build(before,LIMIT))[1]
    real,new = endpoints(origin_prices.build(after,LIMIT))
    decisions = [(0,"empty")]
    for n in range(1,LIMIT+1):
        decisions.append(min((new.value[n],"free-origin menu"),*options(n,real.value)))
    candidate = Prices(2,array('Q',(x for x,_ in decisions)),None)
    if any(a>b for a,b in zip(candidate.value,candidate.value[1:])):
        raise ArithmeticError("core monotonicity")
    margins = []
    for n in range(1,LIMIT+1):
        old = rim_minimum(control,n)[0]
        value,s,b = rim_minimum(candidate,n)
        if n<=11:
            if old!=value:
                raise ArithmeticError("early tie")
        else:
            margins.append((Fraction(old-value,old),n))
        if n in (11,12,13,16,32,42,54,64,101,108,128,129,130):
            print(n,old,value,s,b,decisions[s][1])
        if n==128 and (old,value)!=(8791616,8742464):
            raise ArithmeticError("order 128")
        if n==13 and (old,value)!=(13520,13466):
            raise ArithmeticError("order 13")
    print("Minimum through 130",min(margins))
    if min(margins)[0] < Fraction(338,10**6):
        raise ArithmeticError("early complex margin")


if __name__=="__main__":
    verify()
