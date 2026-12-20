"""Four arithmetic comparisons using a common LITA corner and path control.

Check all integers through 65536. The independent proof above the finite
range is grid_tail.py. The default compares with double-lift.tsv.
"""
import argparse
from array import array
from collections import deque
import csv
from fractions import Fraction
from io import StringIO
from pathlib import Path
import sys

import aligned_maps
from batch_only import covers, density, DEN
from double_lift import price, witness
from eisenstein import exterior
from grid_isolation import boxed
from grid_reuse import N, NAMES, FIELDS, build
from path_prices import endpoints, expand
from weighted_cover import Prices, rim_minimum


# For each basis-point target record the last failing side.
FAIL = {"real": {1:3686, 5:3687, 10:3687, 25:5891, 50:5952, 75:50697, 100:60489},
        "complex": {1:3655, 5:3655, 10:3656, 25:3656, 50:3657, 75:38652, 100:38658}}
EXTRA = (100,1690,1800,2047,2049,3655,3656,3686,3687,4095,4097,8191,8193,10000,
         16383,16385,32767,32769,38080,38100,50448,50449,58827,60489,60490,65535)


def combine(a,b):
    return Prices(a.width,array("Q",map(min,a.value,b.value)),None)


def verify(field, a, b, p, q):
    f,z = a.value,b.value
    queue = deque()
    exact = 0
    fail = FAIL[field]
    for n in range(1,N+1):
        diff = f[n]-z[n]
        while queue and queue[-1][0] >= diff:
            queue.pop()
        queue.append((diff,n))
        while 8*queue[0][1]<7*n:
            queue.popleft()
        target = max((bp for bp,last in fail.items() if last < n), default=0)
        if DEN*queue[0][0] >= target*f[n] or covers(n,f,z,p,target):
            continue
        u,v = boxed(a,p,n)[0],boxed(b,q,n)[0]
        if DEN*(u-v) < target*u:
            raise ArithmeticError(("insufficient margin",field,n,target,u,v))
        exact += 1
    for bp,n in fail.items():
        u,v = rim_minimum(a,n)[0],rim_minimum(b,n)[0]
        if DEN*(u-v)>=bp*u or (bp==1 and u!=v):
            raise ArithmeticError(("claimed endpoint",field,n,bp,u,v))
    print(field, "verified all orders to",N,"exact fallbacks",exact,file=sys.stderr)


def pairs(plans):
    """Use each winning pair's recorded padded side and re-expand leaves."""
    out = {}
    for name in NAMES:
        t = plans[name]
        y = price(N,t)
        out[name] = y
        for i in range(3):
            for k in range(1,(N-1)//100+2):
                expand(plans,name,k,i,closing=True,gauge=True)
        for n in range(1,N+1):
            r,k = witness(y,n)
            a,b,c = r.weights
            if (a*t[0].value[k]+b*t[1].value[k]+c*t[2].value[k]+y.width*r.maps*k*k
                    != y.value[n] or y.value[n]<y.value[n-1]):
                raise ArithmeticError(("pair replay",n,name))
    return out


def example_counts(plans, pairs):
    """The grid-free real examples use an unpeeled pair or control core."""
    for n, expected in ((13312,(396684252160,406110315520)),
                        (25600,(2289779310000,2289779310000))):
        control, old = expand(plans,"real",n,closing=True,gauge=True)
        r,k = witness(pairs["real"],n)
        work, products = r.maps*k*k,0
        for j, t in enumerate(r.weights):
            cost, rank = expand(plans,"real",k,j,closing=True,gauge=True)
            work += t*(3**j*cost+2*(4**j-3**j)*rank)
            products += t*4**j*rank
        if ((old,products) != expected or work != pairs["real"].value[n]
                or work >= control):
            raise ArithmeticError(("leaf products",n))
        print(n,"real prices",control,work,"variable products",old,products,file=sys.stderr)


def report(plans, grids):
    out = pairs(plans)
    example_counts(plans,out)
    paired = (out["real"],exterior(out["cartesian"],out["encoded"]))
    stream = StringIO()
    put = csv.writer(stream,delimiter="\t",lineterminator="\n").writerow
    put(("field","order","control","with_grids","with_exchange","combined",
         "saving","control_core","control_tile","grid_core","grid_tile",
         "exchange_core","exchange_tile","combined_core","combined_tile",
         "combined_core_recipe","combined_tile_recipe"))
    for field,a,g,t in zip(FIELDS,endpoints(plans),grids,paired,strict=True):
        b,c = combine(a,t),combine(g,t)
        data = tuple((u,density(u.value,N)) for u in (a,g,b,c))
        for i in range(1,N+1):
            if (any(u.value[i] < u.value[i-1] for u,p in data)
                    or not 0 < c.value[i] <= g.value[i] <= a.value[i]):
                raise ArithmeticError(("core",field,i))
        verify(field,a,c,data[0][1],data[3][1])

        def recipe(s):
            if not s:
                return "none"
            if c.value[s] == a.value[s]:
                return "control"
            if c.value[s] == g.value[s]:
                return "grid"
            mode = "real" if field == "real" else (
                "cartesian" if t.value[s]==out["cartesian"].value[s] else "encoded")
            r,k = witness(out[mode],s)
            return f"{mode} {r.first}*{r.second}*2^{r.levels} leaf {k}"

        orders = set(range(128,N+1,128)) | set(EXTRA)
        for end in FAIL[field].values():
            orders.update((end,end+1))
        savings = {}
        for n in sorted(orders):
            bills = [boxed(u,p,n) for u,p in data]
            values = [r[0] for r in bills]
            h,u,v,w = values
            if not (w <= min(u,v) <= max(u,v) <= h):
                raise ArithmeticError(("not nested",field,n))
            if n%4096==0 or n in FAIL[field].values():
                if any(rim_minimum(tab,n)[0]!=value for (tab,_),value in
                       zip(data,values,strict=True)):
                    raise ArithmeticError(("independent border",field,n))
            saving = Fraction(h-w,h)
            savings[n] = saving
            details = [x for row in bills for x in row[1:]]
            put((field,n,*values,f"{float(saving):.8%}",*details,
                 recipe(bills[-1][1]),recipe(bills[-1][2])))
        for start,step,bp in ((3456,128,40),(2048,1024,75)):
            if any(DEN*savings[i] < bp for i in range(start,N+1,step)):
                raise ArithmeticError(("aligned margin",field,start))
        if min(savings[2**j] for j in range(11,17)) < Fraction(2,100):
            raise ArithmeticError(("power of two",field))
        for m in (128,1024,2048,4096):
            stats = [(savings[n],n) for n in range(m,N+1,m)]
            last = max((n for saving,n in stats if not saving), default=0)
            low,where = min(row for row in stats if row[1]>last)
            print(field,m,"wins",sum(bool(s) for s,n in stats),"last tie",last,
                  "later minimum",f"{float(low):.8%}","at",where,file=sys.stderr)
    return stream.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report",action="store_true")
    args = parser.parse_args()
    plans = {}
    grids = build(N,True,closing=True,gauge=True,menu=aligned_maps.gauged(),plans=plans)
    data = report(plans,grids)
    if args.report:
        print(data,end="")
    elif data.encode() != Path(__file__).with_name("double-lift.tsv").read_bytes():
        raise ArithmeticError("recorded prices changed")
