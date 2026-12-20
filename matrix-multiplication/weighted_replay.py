"""Reprice the stored grids with explicit outer-layer charges.

This small check assumes the control lower bound proved in weighted-tail.md.
It does not select grids, regenerate the interval partition, or repeat the
large control-prefix verification. It uses the same leaf recursion and the
same directed power bounds as the full verifier.
"""
from fractions import Fraction
from pathlib import Path

from grid_tail import BASES, D, H, M, N, W_LO, grids, power
from path_prices import tables, expand
from weighted_tail import KNOTS, POINT_LIMIT


def leaves():
    for p,q,_,_ in KNOTS:
        options = dict(gauge=True,closing=True,charges=(p,q))
        real = tables(POINT_LIMIT,**options)
        plans = dict(real=real,encoded=tables(POINT_LIMIT,real,True,**options))
        yield {w:[None]+[expand(plans,name,k,**options) for k in range(1,POINT_LIMIT+1)]
               for w,name in ((1,"real"),(2,"encoded"))}


def price(w,upper,plan,points,bases,grids_by_key):
    j,d,z,m,b,k = map(int,plan.split(","))
    if not (0<=j<=3 and 0<=b<=2 and 1<=k<=POINT_LIMIT):
        raise ArithmeticError(("unsupported plan",plan))
    r,a = bases[d]
    grid_rank,grid_cost = grids_by_key[z,m]
    groups = (r+m-1)//m
    side = d*z*k
    linear = w*(a*z*z+groups*grid_cost)*k*k
    rank = groups*grid_rank
    linear = (4**b*linear+3*b*w*(2**b*side)**2//4
              +4*w*rank*(7**b-4**b)*k*k)
    total,products = points[w][k]
    linear += rank*7**b*(total-products)
    rank *= 7**b*products
    side *= 2**b
    if w==2:
        linear += 9*side*side
    # Reprice each actual order-32 level before adding one final allowance.
    for _ in range(j):
        linear = linear*14180+104810*w*side*side
        rank *= 14180
        side *= 32
    if side<upper:
        raise ArithmeticError(("undersized witness",plan,side,upper))
    return rank,linear+10*w*side*side


def replay():
    bases = {d:(r,a) for d,r,a in BASES}
    grid_data = list(grids())
    by_key = {(z,m):(r,a) for z,m,r,a in grid_data}
    if len(bases)!=len(BASES) or len(by_key)!=len(grid_data):
        raise ArithmeticError("ambiguous witness key")
    points = list(leaves())
    top = {1:D*N,2:D*N}
    intervals = tests = 0
    with Path(__file__).with_name("weighted-tail.tsv").open() as fh:
        prices = list(map(Fraction,next(fh).strip().split()[3:]))
        if prices!=[Fraction(p,q) for p,q,*_ in KNOTS]:
            raise ArithmeticError("price knots")
        for row in fh:
            w,low,high,*plans = row.split()
            w,low,high = map(int,(w,low,high))
            if not (len(plans)==len(prices) and N<=low<high==top[w]):
                raise ArithmeticError(("coverage",w,low,high))
            top[w] = low
            lower,curves = [],[]
            for i,plan in enumerate(plans):
                curves.append(price(w,high,plan,points[i],bases,by_key))
                t = prices[i]
                leading = Fraction(1+w,2)*(1+t)*power(low,W_LO)
                second = t*Fraction(KNOTS[i][1+w],100)*power(low,H)
                lower.append(w*Fraction(low*low,M)*(leading+second))
            for i,(s,t) in enumerate(zip(prices,prices[1:])):
                a,b = curves[i]
                c,d = curves[i+1]
                checks = [s,t]
                if b!=d and t<Fraction(c-a,b-d)<s:
                    checks.append(Fraction(c-a,b-d))
                for x in checks:
                    chord = (lower[i]*(x-t)+lower[i+1]*(s-x))/(s-t)
                    if 100*min(a+b*x,c+d*x)>99*chord:
                        raise ArithmeticError(("margin",w,low,high,x))
                    tests += 1
            intervals += 1
    if top!={1:N,2:N}:
        raise ArithmeticError("uncovered lower end")
    print("Repriced",intervals,"intervals and",tests,"endpoints and crossings.")


if __name__=="__main__":
    replay()
