"""Check real and complex price intervals on six practical powers of two.

The control reoptimizes all decisions including its tiled border. Grid
witnesses use classical leaves of side at most eight. See price-curves.md.
"""
import argparse
from array import array
from collections import defaultdict
from fractions import Fraction
from functools import cache
from io import StringIO
from pathlib import Path
import sys

import aligned_maps
from batch_only import density
from cycle_weights import cost, catalog, shared_catalog
from grid_isolation import boxed
from path_prices import expand, tables
from section_total import ceil
from weighted_cover import Prices


ORDERS = tuple(2**i for i in range(11,17))
# (linear price, variable product price, maximum order)
ANCHORS = ((1,1,65536), (1,2,65536), (1,4,65536), (1,8,65536), (0,1,65536),
           (2,5,8192), (1,3,8192), (1,5,8192), (1,6,8192), (2,13,8192), (1,7,8192))


def controls(p,q,limit):
    """The outer interface is always Cartesian. All charges are integers."""
    opt = dict(closing=True,gauge=True,charges=(p,q))
    real = tables(limit,**opt)
    r = real[0].value
    if p:
        a = tables(limit,real,**opt)[0].value
        b = tables(limit,real,encoded=True,**opt)[0].value
        z = array("Q",(min(x,y+9*p*n*n) for n,(x,y) in enumerate(zip(a,b,strict=True))))
    else:
        # The 3-real conversion is free, and every complex branch
        # uses at least three times its real counterpart's products.
        z = array("Q",(3*x for x in r))
    for w,f in ((1,r),(2,z)):
        if any(x<y for x,y in zip(f[1:],f)):
            raise ArithmeticError("nonmonotone control")
        low = density(f,limit)
        # boxed uses this width only to price additions on the border.
        border = Prices(w*p,f,None)
        for n in ORDERS:
            if n<=limit:
                bill,side,tile = boxed(border,low,n)
                yield w,n,p,q,bill,side,tile


def binary(d,r,a,j):
    """Move j binary changes to the front of a whole square identity."""
    h = 4**j
    return d*2**j, r*7**j, a*h+4*r*(7**j-h)+3*j*d*d*h//4


@cache
def bases():
    outer = {}
    for t in (16,32):
        d,r,l,m,z = cost(t)
        for j in range(5):
            outer[f'cycle-{t}-{j}'] = binary(d,r,l+m+z,j)
    for d,r,a,(_,t,h,j) in aligned_maps.transported():
        if h==0 and t==8:
            outer[f'aligned-{t}-{j}'] = (4*d,r,a)
    four = aligned_maps.aligned_four
    for d,r,a,b,(p,t,_,j) in catalog(24):
        if p==24 and t in (8,13,14,16) and j==0:
            for i in range(5):
                outer[f'weighted-{t}-{i}'] = binary(4*d,2*r,four*d*d+2*(a+b),i)
    # Group 42 of the 48 order-four terms in three aligned 14-row
    # grids and use six single cyclic grids for the other two triples.
    for d,r,a,(_,t,h,j) in shared_catalog(14):
        if t==8 and h==0 and j==0:
            k,s,b = outer['cycle-16-0']
            if k!=d or d!=512 or four!=276:
                raise ArithmeticError("mixed grid side or map price")
            for i in range(5):
                outer[f'mixed-{i}'] = binary(4*d,r+6*s,four*d*d+a+6*b,i)
    if len(outer)!=39 or outer['mixed-0']!=(2048,1327379046,8429309264):
        raise ArithmeticError(("base catalogue",len(outer),outer.get('mixed-0')))
    return outer


def choices(n,w):
    """Map each (linear operations, variable products) to a witness."""
    out = {}
    for tag,(d,r,a) in bases().items():
        k = ceil(n,d)
        if k>8:
            continue
        if w==1:
            linear = a*k*k+r*(k**3-k*k)
            products = r*k**3
        else:
            linear = 2*a*k*k+r*(3*k**3+k*k)+9*n*n
            products = 3*r*k**3
        out[linear,products] = (tag,k)
    return out


def hull(options):
    """For t=p/q increasing from zero, the winning slope cannot increase."""
    stack = []
    for a,b in sorted(options,reverse=True):
        while stack:
            (x,y),start = stack[-1]
            if x==a:  # the smaller intercept comes last
                stack.pop()
                continue
            t = Fraction(b-y,x-a)
            if t<=start:
                stack.pop()
                continue
            break
        stack.append(((a,b),t if stack else Fraction(0)))
    return [(t,line) for line,t in stack if t<1]


def segments(anchors,options):
    """Cut at all control samples and all switches of the chosen grid witness."""
    path = hull(options)
    ts = sorted(anchors)
    if ts[0]!=0 or ts[-1]!=1 or not path or path[0][0]!=0:
        raise ArithmeticError("missing price endpoint")
    for x,y in zip(ts,ts[1:]):
        knots = sorted({x,y,*[t for t,_ in path if x<t<y]})

        def lower(t):
            return anchors[x]+(anchors[y]-anchors[x])*(t-x)/(y-x)

        for l,h in zip(knots,knots[1:]):
            _,(a,b) = max(pair for pair in path if pair[0]<=l)
            floors = lower(l),lower(h)
            for p in (l,h):
                if a*p+b!=min(i*p+j for i,j in options):
                    raise ArithmeticError(("incorrect witness",p))
            margin = min(1-(a*p+b)/v for p,v in zip((l,h),floors))
            yield l,h,*floors,*options[a,b],a,b,margin


def check_paths():
    """Independently recover the linear and product counts of chosen plans."""
    for p,q in ((0,1),(1,1),(2,5),(1,8)):
        opt = dict(charges=(p,q),closing=True,gauge=True)
        real = tables(512,**opt)
        plans = {"real":real, "cartesian":tables(512,real,**opt),
                 "encoded":tables(512,real,encoded=True,**opt)}
        for mode,plan in plans.items():
            for i,tab in enumerate(plan):
                for n in range(1,len(tab.value)):
                    c,r = expand(plans,mode,n,i,**opt)
                    price = (c-r)*p*3**i+q*r*4**i+p*(4**i-3**i)*r
                    if price!=tab.value[n] or (p==0 and mode!="real" and price!=3*real[i].value[n]):
                        raise ArithmeticError(("weighted expansion",mode,i,n))
    opt = dict(closing=True,gauge=True)
    t = {"real":tables(4096,**opt)}
    if expand(t,"real",4096,**opt)!=(41943103808,17431644160):
        raise ArithmeticError("order-4096 example")


def prices(controls_text):
    check_paths()
    data = defaultdict(dict)
    expected = {(w,n,p,q) for p,q,N in ANCHORS for w in (1,2) for n in ORDERS if n<=N}
    for line in controls_text.splitlines()[1:]:
        w,n,p,q,c,s,b = map(int,line.split())
        expected.remove((w,n,p,q))
        if not 7*n<=8*s<=8*n or not 0<=b<=n or (b==0)!=(n==s) or c<1:
            raise ArithmeticError("invalid anchor")
        data[w,n][Fraction(p,q)] = Fraction(c,q)
    if expected:
        raise ArithmeticError("missing anchors")
    out = StringIO()
    print("width\torder\tlow\thigh\tcontrol_floor_low\tcontrol_floor_high\tgrid"
          "\tpoint_side\tlinear\tproducts\tminimum_saving",file=out)
    for (w,n),anchors in sorted(data.items()):
        records = list(segments(anchors,choices(n,w)))
        edge = 0
        for row in records:
            l,h = row[:2]
            if l!=edge or h<=l:
                raise ArithmeticError("gap in price intervals")
            edge = h
            print(w,n,*row,sep="\t",file=out)
        bound = min(row[-1] for row in records)
        i = ORDERS.index(n)
        target = ((298,326,298,284,378,501),(79,79,228,324,420,1237))[w-1][i]
        pure = (775,594,1148,2649,2037,1962)[i]
        at_zero = 1-Fraction(records[0][-2],anchors[0])
        if edge!=1 or 10000*bound < target or 10000*at_zero < pure:
            raise ArithmeticError(("margin",w,n,bound))
        print("width",w,"side",n,"segments",len(records),
              "minimum %.6f%%"%float(100*bound),file=sys.stderr)
    return out.getvalue()


def recompute():
    out = StringIO()
    print("width\torder\tlinear_price\tproduct_price\tcontrol\tcore\ttile",file=out)
    for p,q,N in ANCHORS:
        print("Checking charges",p,q,"through",N,file=sys.stderr,flush=True)
        for row in controls(p,q,N):
            print(*row,sep="\t",file=out)
    return out.getvalue()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick",action="store_true",help="use recorded control samples")
    mode.add_argument("--emit-control",action="store_true",help="print recomputed control samples")
    mode.add_argument("--emit-intervals",action="store_true",help="derive intervals from recorded control")
    args = parser.parse_args()
    control = Path(__file__).with_name("price-controls.tsv")
    proof = control.with_name("price-intervals.tsv")
    source = control.read_text() if args.quick or args.emit_intervals else recompute()
    if args.emit_control:
        print(source,end="")
    else:
        if source.encode()!=control.read_bytes():
            raise ArithmeticError("price-controls.tsv disagrees with the optimizer")
        result = prices(source)
        if args.emit_intervals:
            print(result,end="")
        elif result.encode()!=proof.read_bytes():
            raise ArithmeticError("price-intervals.tsv differs")
