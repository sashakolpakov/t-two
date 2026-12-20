"""One-percent grid saving for every price and every side at least 131072.

Run python3 -B -S weighted_tail.py to verify weighted-tail.tsv, or add
--intervals to generate it. See weighted-tail.md for the continuous-price
induction and extension beyond D*N. All comparisons use exact arithmetic.
"""
import argparse
from fractions import Fraction
from io import StringIO
from pathlib import Path
import sys

from grid_tail import (BASES, C, D, H, M, N, POINT_LIMIT, PREFIX, W_HI, W_LO,
                       check_induction, grids, power)
from path_prices import expand, tables


# Decreasing t=P/Q. Last two columns give 100*g_w(x)/x for x=P/(P+Q)>0.
KNOTS = ((1, 1, 275, 384), (2, 3, 311, 433), (1, 2, 342, 476),
         (1, 3, 394, 548), (1, 4, 438, 605), (1, 8, 551, 757),
         (1, 16, 622, 834), (1, 32, 699, 849), (0, 1, 0, 0))
T = tuple(Fraction(p,q) for p,q,_,_ in KNOTS)
GOAL = Fraction(99,100)


def profile():
    if not (N == 131072 and T[0] == 1 and T[-1] == 0 and all(a>b for a,b in zip(T,T[1:]))
            and KNOTS[0][2:] == C[1:] and KNOTS[-1][2:] == (0,0)
            and all(a >= C[1] and b >= C[2] and 3*a-2*b >= 4
                    for _,_,a,b in KNOTS[:-1])):
        raise ArithmeticError("price profile endpoints or conversion")
    x = [t/(1+t) for t in T]
    for w in (1,2):
        g = [u*row[1+w]/100 for u,row in zip(x,KNOTS)]
        slopes = [(a-b)/(u-v) for a,b,u,v in zip(g,g[1:],x,x[1:])]
        if slopes[0] < 0 or slopes != sorted(slopes):
            raise ArithmeticError("profile must be increasing and concave in x")


def finite():
    """Check the lower profile in all three modes and expand concrete leaves."""
    leaves = {1: [], 2: []}
    powers = [(power(n,W_HI,True), power(n,H,True)) for n in range(1,PREFIX+1)]
    for row in KNOTS:
        p,q = row[:2]
        opts = dict(closing=True, gauge=True, charges=(p,q))
        plans = {}
        for name in ("real","cartesian","encoded"):
            # At p=0 the rank induction suffices even on the finite prefix.
            tab = tables(PREFIX if p else POINT_LIMIT, plans.get("real"),
                         encoded=name=="encoded", **opts)
            plans[name] = tab
            w = tab[0].width
            if p:
                for n,(leading,second) in enumerate(powers,1):
                    f = tab[0].value[n]
                    bill = (f+8*p*w*n*n)*200*M
                    target = w*n*n*((1+w)*(p+q)*100*leading+2*p*row[1+w]*second)
                    if bill < target or (n < 16 and 2*f < (p+q)*w*n**3):
                        raise ArithmeticError(("prefix",name,n,p,q))
            if name != "cartesian":
                counts = [(0,0)]
                for k in range(1,POINT_LIMIT+1):
                    c,r = expand(plans,name,k,**opts)
                    counts.append((c-r,r))
                leaves[w].append(counts)
        print("Control and leaf counts verified at",Fraction(p,q),file=sys.stderr)
    return {w:list(zip(*columns)) for w,columns in leaves.items()}


def candidates(n,w,leaves):
    """Minimize the adjusted R+t*A bound separately at each price knot."""
    best = [None]*len(T)
    for j in range(4):
        h = (n-1)//32**j+1
        if h < 15000:
            continue
        mult = 14180**j
        for d,r,a in BASES:
            for z,rows,rank,maps in grids():
                groups = (r+rows-1)//rows
                d0,r0,a0 = d*z,groups*rank,groups*maps+a*z*z
                for b in range(3 if h <= 262144 else 1):
                    side = 2**b*d0
                    k = (h-1)//side+1
                    if k > POINT_LIMIT:
                        continue
                    # Transport the binary changes across the entire identity.
                    factor = mult*7**b*r0
                    linear = 4**b*a0 + 4*r0*(7**b-4**b) + 3*b*4**b*d0**2//4
                    base = mult*(w*k*k*linear+(10*w+9*(w==2))*(side*k)**2)
                    for i,(la,lr) in enumerate(leaves[k]):
                        R,A = factor*lr,base+factor*la
                        p,q,_,_ = KNOTS[i]
                        cost = p*A+q*R
                        if best[i] is None or cost < best[i][0]:
                            best[i] = cost,R,A,(j,d,z,rows,b,k)
    if any(item is None for item in best):
        raise ArithmeticError(("no witness",w,n))
    return best


def vertices(best):
    """Knot values and the switch between the two neighboring witnesses."""
    for i,(_,r,a,_) in enumerate(best):
        yield i, Fraction(0), r+T[i]*a
        if i+1 == len(T):
            break
        _,s,b,_ = best[i+1]
        hi,lo = T[i],T[i+1]
        if r+hi*a > s+hi*b or r+lo*a < s+lo*b:
            raise ArithmeticError("price endpoint orientation")
        if a != b:
            t = Fraction(r-s,b-a)
            if not lo <= t <= hi:
                raise ArithmeticError("price switch outside interval")
            yield i, (hi-t)/(hi-lo), r+t*a


def ratio(w,n,tests):
    """Maximum adjusted fraction of the lower positive part at price vertices."""
    leading,second = power(n,W_LO),power(n,H)
    B = []
    for row in KNOTS:
        p,q = row[:2]
        value = w*n*n*((1+w)*(p+q)*100*leading+2*p*row[1+w]*second)
        B.append(Fraction(value,200*M*q))
    return max(cost/(B[i] if not u else B[i]+u*(B[i+1]-B[i]))
               for i,u,cost in tests)


def chain(w,leaves,out):
    """Cover the real interval [N,D*N] by closed intervals sharing endpoints."""
    n,count = D*N,0
    while n > N:
        best = candidates(n,w,leaves)
        tests = tuple(vertices(best))
        # Guess a lower end using cubic growth, then certify it directly.
        factor = (2+ratio(w,n,tests)/GOAL)/3
        lo = max(N,(n*factor.numerator-1)//factor.denominator+1)
        if lo >= n or ratio(w,lo,tests) > GOAL:
            raise ArithmeticError(("uncovered order",w,n,lo))
        print(w,lo,n,*(",".join(map(str,row[-1])) for row in best),
              sep="\t",file=out)
        count += 1
        n = lo
    return count


def verify(emit=False):
    check_induction()
    profile()
    leaves = finite()
    out = StringIO()
    print("width","lower","upper",*T,sep="\t",file=out)
    for w in (1,2):
        count = chain(w,leaves[w],out)
        print("Verified width",w,"intervals",count,"from",N,"to",D*N,file=sys.stderr)
    data = out.getvalue()
    if emit:
        print(data,end="")
    elif data.encode() != Path(__file__).with_name("weighted-tail.tsv").read_bytes():
        raise ArithmeticError("weighted-tail.tsv differs from recomputed witnesses")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intervals",action="store_true")
    verify(parser.parse_args().intervals)
