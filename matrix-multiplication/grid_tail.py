"""An unbounded grid saving against the path-optimized no-grid recursion.

Run python3 -B -S grid_tail.py to check grid-tail.tsv and all claims, or
add --intervals to emit the explicit schedules. Only integer inequalities
certify prices. Both sides include the additive corner change.

Let w be the real width, W=log_32(14180), H=74/27, c=(2.75,3.84)
according as w=1,2. Put B(n)=w[(1+w)n^W+c n^H]. A no-grid core in
any internal mode has T_k(n)/4^k at least

    w[(1+w)n^W + (3/4)^k (c n^H-8n^2)].

Here T_k minimizes 3^k C + 2(4^k-3^k)R including the four-term paths.
For all plans 2R >= w(1+w)n^W by rank-count induction on their recipes,
including the three-real-product conversion and the rectangular step.
Thus the T_0 check on the finite prefix proves the whole weighted family
there by convex combination. Beyond the prefix use the recurrence at
every k. Write E for e*q. In a shared square its normalized child
multiplicities are r-4E at k and 4E at k+1. They sum to r for the
leading power, and to r-E after weighting by (3/4)^k and dividing it out.
The latter smaller coefficient explains the second exponent.

The no-grid price with an optimized border is at least B(n)-8wn^2 for
n>=N. The interval certificates use padded grids and ordinary outer
32-layers. Their endpoint proof works at every real n in [N,D*N].
Above this band a repeated 24-row grid, one per scale factor D, keeps
the saving because its point count is less than D^H. This last extension
allows multiple grid stages. The no-grid control is unchanged throughout.
"""
from array import array
import argparse
from functools import cache
from io import StringIO
from pathlib import Path
import sys

from batch_only import covers, density
from eisenstein import exterior
from live_fibres import compact
from path_prices import steps, tables


START = 65536
PREFIX = 12288
N = 131072
M = 10000
C = (0, 275, 384)  # c in hundredths
Q = 18**3
D = 32*Q
POINT_LIMIT = 256
H = (74, 27)
W_LO, W_HI = (913, 331), (331, 120)
BASES = tuple((d,r,a) for d,r,a,_,q,_ in steps(closing=True,gauge=True)
              if q == 1 and d >= 3)


def power(n, exponent, upper=False):
    """Bound M*n^(exponent-2). The float only suggests a starting integer."""
    a,b = exponent
    x = int(M*n**((a-2*b)/b))
    target = n**(a-2*b)*M**b
    while x**b > target:
        x -= 1
    while (x+1)**b <= target:
        x += 1
    return x+int(upper)


def bound(w, n, upper=False):
    """Lower or upper integer bound on 100*M*B(n)."""
    leading = power(n, W_HI if upper else W_LO, upper)
    second = power(n, H, upper)
    return w*n*n*(100*(1+w)*leading + C[w]*second)


def check_induction():
    rates = steps(closing=True,gauge=True)
    if not (32**913 < 14180**331 and 14180**120 < 32**331 and
            74*331 < 913*27 and len(rates) == 179 and
            (32,14180,104810) in BASES):
        raise ArithmeticError("incorrect square menu or exponents")
    for d,r,a,e,q,b in rates:
        if (d,r) != (32,14180) and r**120 < d**331:
            raise ArithmeticError(("rank floor",d,r))
        if r < 4*e*q:
            raise ArithmeticError("overlapping paths")
        m = PREFIX//d+1
        for count,rebate in ((0,0), (e*q,b)):
            ell = r-count
            gap = M*ell-d*d*power(d,H,True)
            deficit = 8*(ell-d*d)-a+rebate
            # At v>=m require c(ell-d^H)v^(H-2) >= deficit.
            # The right side of the induction increases up to d*v.
            if gap <= 0 or C[1]*gap*power(m,H) < 100*M*M*deficit:
                raise ArithmeticError(("square maps", d,r,count))

    # For n>PREFIX, n^(H-2)>=100, n^(3-W)>6.
    # Classical stopping pays the whole bound in either width. In HK,
    # x=ceil(n/3), h=ceil(n/6) are at most .36n,.18n. Each positive
    # power gains a factor >1.1, enough for even 32n^2 in deficits.
    # Conversion has exact leading coefficient, with 4n^2 or 5n^2
    # additional operations. The surplus in c pays the 4n^2 deficit.
    if not (power(PREFIX,H) >= 100*M and 331*5 < 14*120 and PREFIX > 6**5
            and 0 < C[1] <= C[2] and
            all(2*w*600 > 100*(1+w)+C[w] for w in (1,2)) and
            3**331 < 21**120 and 6**331 < 141**120 and
            150*(141+4*21) > 11*21*141 and
            100*(PREFIX+2) <= 108*PREFIX and 100*(PREFIX+5) <= 108*PREFIX and
            15*8*(36**2+4*18**2) < 32*100**2 and C[1] > 10*(32-8) and
            3*C[1]-2*C[2] >= 4):
        raise ArithmeticError("other weighted branches")

    # The derivative of B(n)/(wn^3)-8/n is negative from 16 onward.
    # Use 3-W>.24, 3-H>.255, 16^(W-2)>8 and 16^(H-2)>6.
    # From N onward this density is <1 since N^(3-W)>10.
    if not (331*100 < 276*120 and 74*1000 < 2745*27 and
            913*4 > 11*331 and 16**20 > 6**27 and
            2*240*8*100 + C[1]*255*6 > 8*100000 and N > 10**5 and
            300+C[2] < 1000):
        raise ArithmeticError("border density")

    # Each ordinary 32-layer and each D-layer maps the adjusted cost
    # C_s+10ws^2 to at most its product count times this quantity.
    rows,points,maps = compact(24,18)
    groups = (14180+rows-1)//rows
    rho = groups*points
    linear = groups*maps+104810*Q*Q
    if not (rows == 24 and groups == 591 and rho == 253358437684728 and
            linear == 2494564342179840 and linear <= 10*(rho-D*D) and
            104810 <= 10*(14180-32**2) and (100*rho)**27 <= 91**27*D**74):
        raise ArithmeticError("scale charges")
    print("Induction through all path depths, D, products, maps", D,rho,linear,
          file=sys.stderr)


def prefix(w, table):
    """For all path depths the remaining part of the base case is rank."""
    for n in range(1,PREFIX+1):
        f = table.value[n]
        if ((f+8*w*n*n)*100*M < bound(w,n,True) or
                (n < 16 and f < w*n**3)):
            raise ArithmeticError(("finite lower bound",w,n))


@cache
def grids():
    """q digit capacity, p simultaneous products, point count and map cost."""
    return tuple((t**3,*compact(p,t)) for t in range(6,27) for p in (12,14,24))


def bridge(w, control, points):
    """Every tiled control order from START through N, retaining a rim if needed."""
    z = array("Q",[2**64-1])*(N+1)
    for d,r,a in BASES:
        for q,p,rank,maps in grids():
            group = (r+p-1)//p
            for k in range(1,min(POINT_LIMIT, (N-1)//(d*q)+1)+1):
                v = q*k
                s = d*v
                for encoded,f in enumerate(points):
                    work = group*(rank*f[k]+w*maps*k*k)+w*a*v*v+9*encoded*s*s
                    z[min(N,s)] = min(z[min(N,s)],work)
    for n in range(N-1,0,-1):
        z[n] = min(z[n], z[n+1])
    f = control.value
    p = density(f,N)
    for n in range(START,N+1):
        bp = 300 if w == 2 else (200 if n >= 73728 else 100)
        if not covers(n, f, z, p, bp):
            raise ArithmeticError(("finite border",w,n,bp))
    print("Bridge",w,START,N,"all integers, optimized control borders",file=sys.stderr)


def schedule(n,w,f):
    """Cheapest adjusted upper bound among the finite witness choices."""
    best = None
    for j in range(4):
        scale = 32**j
        h = (n-1)//scale+1
        for d,r,a in BASES:
            for q,p,rank,maps in grids():
                k = (h-1)//(d*q)+1
                if k > POINT_LIMIT:
                    continue
                v = q*k
                s = d*v
                work = ((r+p-1)//p)*(rank*f[k]+w*maps*k*k)+w*a*v*v
                if w == 2:
                    work += 9*s*s
                charge = 14180**j*(work+10*w*s*s)
                choice = (charge,j,d,q,p,k,s*scale)
                if best is None or choice < best:
                    best = choice
    if best is None or best[-1] < n:
        raise ArithmeticError(("short grid",n,w))
    return best


def tail(w,f,out):
    """Descending closed intervals, also valid for nonintegral scaled orders.

    Beyond D*N divide the requested side by D until it falls in [N,D*N].
    Applying the D-layer once multiplies B by at least D^H, and adjusted
    charge by at most .91 D^H. This retains even the top band's 5 percent
    when the scaled order falls in the lowest band.
    """
    n = D*N
    total = 0
    for stop,percent in ((4*N,5),(2*N,3 if w==1 else 5),(N,1 if w==1 else 2)):
        count = 0
        while n > stop:
            plan = schedule(n,w,f)
            # For every real side in [a,n], 100*charge <= (100-percent)*B(a).
            bill = 100*plan[0]*100*M
            lo,hi = stop-1,n-1
            if (100-percent)*bound(w,hi) < bill:
                raise ArithmeticError(("uncovered boundary",w,n,percent,plan))
            while lo+1 < hi:
                m = (lo+hi)//2
                if (100-percent)*bound(w,m) >= bill:
                    hi = m
                else:
                    lo = m
            print(w,hi,n,percent,*plan,sep="\t",file=out)
            n = hi
            count += 1
        total += count
        print("Tail",w,"to",stop,"saving %",percent,"intervals",count,file=sys.stderr)
    if n != N:
        raise ArithmeticError("incomplete interval chain")
    return total


def verify(emit=False):
    check_induction()
    out = StringIO()
    print("width\tlower\tupper\tpercent\tadjusted_bound\tlayers\tbase\tcapacity\trows"
          "\tpoint_side\tpadded_side",file=out)
    real = tables(N,closing=True,gauge=True)
    prefix(1,real[0])
    bridge(1,real[0],(real[0].value,))
    first = tail(1,real[0].value,out)
    cart = tables(N,real,closing=True,gauge=True)[0]
    encoded = tables(N,real,encoded=True,closing=True,gauge=True)[0]
    prefix(2,cart)
    prefix(2,encoded)
    bridge(2,exterior(cart,encoded),(cart.value,encoded.value))
    second = tail(2,encoded.value,out)
    data = out.getvalue()
    if emit:
        print(data,end="")
    elif data.encode() != Path(__file__).with_name("grid-tail.tsv").read_bytes():
        raise ArithmeticError("grid-tail.tsv differs from recomputed intervals")
    print("Verified real/complex intervals",first,second,file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intervals", action="store_true")
    verify(parser.parse_args().intervals)
