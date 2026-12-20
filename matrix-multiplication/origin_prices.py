"""Compare the free-origin extension with the common 179-step control.

Real operation charges are one for every addition, nonunit scale and
variable product. All choices, including the tiled border, are optimized
separately. The two controls isolate the effect of the closing sums.
"""
import argparse
import csv
from fractions import Fraction
from functools import cache
from io import StringIO
from pathlib import Path

import closing_sums
import zero_section
from batch_only import BASES, density
from grid_isolation import boxed
from path_prices import tables,steps,endpoints
from section_total import ceil
from weighted_cover import rim_minimum


N = 4096
PRIOR = steps(closing=True,gauge=True)


def menus():
    """Keep the pinned choice available at every node, also inside a path."""
    old,extra = [],[]
    for (d,r,a,e,q,rebate),(_,_,_,b,j) in zip(PRIOR,BASES,strict=True):
        if b>=10:
            h = 4**j
            a -= h*closing_sums.saving(b)
            bill = a-h*zero_section.saving(b)+24*(q-h)
            extra.append((d,r+6*q,bill,e+3,q,(e+3)*(4*q-3*h)))
        old.append((d,r,a,e,q,rebate))
    if len(old)!=179 or len(extra)!=140:
        raise ArithmeticError("incomplete base list")
    return PRIOR,tuple(old),tuple(old+extra)


def build(menu,limit=N,*,hk_maps_cost=None):
    opts = dict(menu=menu,closing=True,gauge=True,hk_maps_cost=hk_maps_cost)
    real = tables(limit,**opts)
    return dict(real=real,cartesian=tables(limit,real,**opts),
                encoded=tables(limit,real,True,**opts))


def plans(menu,records,*,hk_maps_cost=(22,21)):
    """Expand one optimizer choice into unweighted charges and product counts."""
    @cache
    def visit(mode,n,k):
        tab = records[mode][k]
        w,code = tab.width,tab.path[n]
        if code==0:
            c,r = w*(2*w*n-1)*n*n,w*w*n**3
        elif code==1:
            a,b = visit("real",n,k)
            c,r = 3*a+(4 if mode=="encoded" else 5)*n*n,3*b
        elif code==-1:
            x,y,h = ceil(n,3),ceil(n,2),ceil(n,6)
            a,b = visit(mode,x,k)
            g,j = visit(mode,h,k)
            left_right,test = hk_maps_cost
            c = 15*(a+4*g+w*x*x)+w*(left_right*x*y+test*x*x)
            r = 15*(b+4*j)
        else:
            share,key = divmod(code-2,len(menu))
            d,count,bill,paths,q,rebate = menu[key]
            v = ceil(n,d)
            u = paths*q if share else 0
            a,b = visit(mode,v,k)
            c = (count-4*u)*a+w*(bill-share*rebate)*v*v
            r = (count-4*u)*b
            if u:
                a,b = visit(mode,v,k+1)
                c += u*(3*a+2*b)
                r += u*4*b
        if 3**k*c+2*(4**k-3**k)*r!=tab.value[n]:
            raise ArithmeticError(("weighted price",n,k,mode))
        return c,r

    def full(width,n,result):
        def choose(u):
            if width==1:
                return visit("real",u,0)
            a,b = visit("cartesian",u,0)
            c,r = visit("encoded",u,0)
            return (a,b) if a<=c+9*u*u else (c+9*u*u,r)
        total,s,b = result
        cost,rank = choose(s)
        if b:
            c,r = choose(b)
            cost += width*n*n
            for x,y,z in ((n,n-s,n),(n-s,s,n),(s,s,n-s)):
                boxes = ceil(x,b)*ceil(z,b)
                count = ceil(y,b)
                cost += boxes*(count*c+(count-1)*width*b*b)
                rank += boxes*count*r
        if cost!=total:
            raise ArithmeticError(("border charge",width,n,result,cost))
        return rank
    return full


def compare():
    runs = []
    for menu in menus():
        records = build(menu)
        runs.append(([(u,density(u.value,N)) for u in endpoints(records)],plans(menu,records)))
    for i,field in enumerate(("real","complex")):
        for n in range(1,N+1):
            rows = [boxed(*tabs[i],n) for tabs,_ in runs]
            costs = [t[0] for t in rows]
            if not costs[0]>=costs[1]>=costs[2]>0:
                raise ArithmeticError("non-nested prices")
            if n in (129,130,227,228) or n%256==0:
                for (tabs,_),price in zip(runs,costs):
                    if rim_minimum(tabs[i][0],n)[0]!=price:
                        raise ArithmeticError(("independent scan",field,n))
            prod = [calc(i+1,n,row) for (_,calc),row in zip(runs,rows)]
            yield field,n,costs,prod,rows


def check(emit=False):
    floors = {"real":(228,3686,62,816),"complex":(130,3655,34,338)}
    lows = {field: [Fraction(1),Fraction(1)] for field in floors}
    out = StringIO()
    put = csv.writer(out,delimiter="\t",lineterminator="\n").writerow
    put(("field","order","control","closing_sums","free_origin",
         "control_products","closing_products","free_products","control_core","control_tile",
         "closing_core","closing_tile","free_core","free_tile"))
    count = 0
    for field,n,costs,prod,rows in compare():
        start,end,ppm,first = floors[field]
        if n==start-1 and costs[0]!=costs[-1]:
            raise ArithmeticError("preceding order should tie")
        if start<=n<=end:
            gain = Fraction(costs[0]-costs[-1],costs[0])
            lows[field][0] = min(lows[field][0],gain)
            if n<=1024:
                lows[field][1] = min(lows[field][1],gain)
            if 10**6*gain<(first if n<=1024 else ppm):
                raise ArithmeticError(("margin",field,n))
        if n in (256,512,1024) and not costs[0]>costs[1]>costs[2]:
            raise ArithmeticError("missing separate contributions")
        if n%16==0 or n in (start-1,start,end,938,940,1460,1878,3147,3592):
            put((field,n,*costs,*prod,*(v for row in rows for v in row[1:])))
        count += 1
    if count!=2*N:
        raise ArithmeticError("incomplete order range")
    for field,(a,b) in lows.items():
        print(field,"minimum to bridge",a,"through 1024",b)
    if emit:
        Path(__file__).with_name("zero-section.tsv").write_bytes(out.getvalue().encode())
    elif out.getvalue().encode()!=Path(__file__).with_name("zero-section.tsv").read_bytes():
        raise ArithmeticError("zero-section.tsv differs")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-table",action="store_true")
    check(parser.parse_args().write_table)
