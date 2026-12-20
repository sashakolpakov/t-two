"""Split a chosen set of reverse pairs after the common binary axes."""
import argparse
from bisect import bisect_left, bisect_right
import csv
from fractions import Fraction
from functools import cache
from math import isqrt

from batch_only import BASES, density
from grid_isolation import boxed
from lane_grid import price
from path_prices import endpoints
from weighted_cover import rim_minimum
import cycle_weights

import joint_savings as js
import path_depth
import shear_potential as maps
from path_sums import saving as prior


def discounts():
    for (gain,extra),(_,_,_,b,i) in zip(js.discounts(),BASES,strict=True):
        if b>=10:
            extra += 4**i*(maps.saving(b,1)-prior(b))
        yield gain,extra


@cache
def ordered(d,pin):
    """Both directions per pair. Reserve the two border aliases per label."""
    pairs = []
    seen = set()
    z = [0]
    for j in range(1,d):
        for i in range(j):
            if (pin and (i,j)==(0,1)) or j-i in (2,d-2):
                continue
            pairs.append((i,j))
            seen.update((i,j))
            z.append(len(seen))
    return pairs,z


def schedules(limit):
    for row in maps.rows():
        b,pin,_,_,_ = row
        _,z = ordered(b//2,pin)
        for i in range(7):
            for v in range(3,16):
                if b*(v<<i)>limit+128:
                    break
                n,x,y = path_depth.price(row,i,0,v)
                k,h = divmod(v,2)
                for w,(total,r) in enumerate((x,y),1):
                    q = 1 if w==1 else 3
                    f = 3*w*4**i*k*k
                    inner = q*3*7**i*18*(3*k*k+k*h)
                    saved = q*7**i*24*k**3
                    linear = 14*f+inner-saved
                    yield n,w,(total-r,r,f,linear,saved,z,(b,pin,i,v))


def menu(limit):
    D = [{},{},{}]
    for n,w,plan in schedules(limit):
        D[w].setdefault(n,[]).append(plan)
    return [(sorted(d),d) for d in D]


def choose(schedules,n,l,r,s,extra,products,start):
    sides,plans = schedules

    def score(a,b):
        return min((l-a)*r,(r-b)*l)

    best = score(*start[:2])
    out = start
    targets = [(n,0,0)]
    if s<n:
        targets.append((s,extra-products,products))
    for side,x,p in targets:
        stop = side+min(128,side//20)
        for m in sides[bisect_left(sides,side):bisect_right(sides,stop)]:
            for a,b,f,u,h,z,tag in plans[m]:
                a += x
                b += p
                hi = len(z)-1
                if score(a+min(0,u*hi),b-h*hi)<=best:
                    continue
                lo = 0
                # Linear cost increases and product count decreases for u>=0.
                while lo<hi and u>=0:
                    mid = (lo+hi)//2
                    if (a+u*mid+z[mid]*f)*r >= (b-h*mid)*l:
                        hi = mid
                    else:
                        lo = mid+1
                # Up to five more individual paths, with no delayed sums.
                # Their linear surcharge per six is u + (18-14)*f.
                for j in range(max(0,hi-1) if u>=0 else 0,hi+1):
                    for p0 in range(6 if j<len(z)-1 else 1):
                        A = a+u*j+z[j]*f+(u+4*f)*p0//6
                        B = b-h*j-h*p0//6
                        key = score(A,B)
                        if key>best:
                            best = key
                            name = "/".join(map(str,("pairs",side,*tag,j,p0)))
                            out = A,B,name
    return out


LIMIT = 16384


@cache
def cycle(t,k,w):
    n,x,y = price(t,k,0,1,1,True)
    r,c = x if w==1 else y
    # Second derivation via the uncut cycle and its three separate map charges.
    d,rank,*maps_ = cycle_weights.cost(t)
    real = rank*(2*k-1)*k*k+sum(maps_)*k*k
    split = min(3*real+5*n*n,2*sum(maps_)*k*k+3*rank*(2*k-1)*k*k
                +min(5*rank*k*k,4*rank*k*k+9*n*n))
    if (n!=d*k or x!=(rank*k**3,real) or y!=(3*rank*k**3,split)):
        raise ArithmeticError("uniform cycle")
    return n,c-r,r


def adjust(n,w,l,r,start):
    """Aim at the crossing in each cycle's identical independent real leaves."""
    a,b,_ = start
    best = min((l-a)*r,(r-b)*l)
    plan = start
    for k in range(3,18):
        digit = isqrt((n-1)//(2*k))+1
        for t in (digit,digit+1):
            side,A,B = cycle(t,k,w)
            if side<n:
                raise ArithmeticError("short cycle")
            v = k//2
            saved,extra = v**3,(12-v)*v*v
            if (l-A)*r<=best:
                continue
            m = B//k**3
            j = (l*B-r*A)//(extra*r+saved*l)
            for i in (min(m,max(0,j)),min(m,max(0,j+1))):
                a,b = A+i*extra,B-i*saved
                key = min((l-a)*r,(r-b)*l)
                if key>best:
                    best = key
                    plan = a,b,f"cycle/{t}/{k}/{i}"
    return plan


@cache
def base_charge(b,pin):
    (row,) = [p for p in maps.rows() if p[:2]==(b,pin)]
    return row[2:]


def verify(current,plan,old):
    """Reprice the chosen plan directly from its tags and signed group counts."""
    w,n,c,r,leaves,gain,_,(s,x,p) = current
    a,b,tag = plan
    kind,*params = tag.split("/")
    if kind=="prior":
        expected = old[:2]
    elif kind=="cycle":
        t,k,j = map(int,params)
        N,A,B = cycle(t,k,w)
        v = k//2
        if N<n or not 0<=j<=B//k**3:
            raise ArithmeticError("cycle count")
        expected = A+j*(7*(v-1)*v*v+15*v*v-(2*v-1)*4*v*v),B-j*v**3
    elif kind=="leaf":
        linear,products = c-r-gain,r
        used = set()
        for change in params:
            v,k,m = map(int,change.split("."))
            if (v,k) in used or m<0 or m>leaves[v,k]:
                raise ArithmeticError("leaf multiplicity")
            used.add((v,k))
            saved = 4**k*m*(v//2)**3
            products -= saved
            linear += 12*m*3**k*(v//2)**2-saved
        expected = linear,products
    elif kind=="pairs":
        side,d,pin,i,v,j,h = map(int,params)
        rank,charge,paths = base_charge(d,pin)
        eligible,_ = ordered(d//2,pin)
        t = v<<i
        N = d*t
        if not (side in (n,s) and side<=N and 0<=6*j+h<=6*len(eligible) and 0<=h<6):
            raise ArithmeticError("invalid selection")
        touched = len({q for pair in eligible[:j] for q in pair})
        groups = rank-paths
        carried = 14*j+touched+3*h
        k = v//2
        # Count the common axes, then the selected terms and the untouched ones.
        ext = (charge+d*d-rank)*t*t+3*(i*N*N//4+carried*4**i*k*k)
        inner = 3*groups*v*v*sum(3*7**a*4**(i-1-a) for a in range(i))
        inner += 3*7**i*3*(6*j+h)*(3*k*k+k*(v%2))
        selected = 4*(6*j+h)
        real = 7**i*((rank-selected)*v**3+selected*(v**3-8*k**3+7*k**3))
        if w==1:
            linear,products = ext+inner+real-N*N,real
        else:
            split = min(4*groups*t*t,3*groups*t*t+9*N*N)
            linear,products = 2*ext+3*inner+3*real-2*N*N+split,3*real
        expected = (linear,products) if side==n else (linear+x-p,products+p)
    else:
        raise ArithmeticError(("unknown recipe",kind))
    if expected!=plan[:2]:
        raise ArithmeticError((expected,plan))


def borders(tables):
    for w,f in enumerate(endpoints(tables),1):
        p = density(f.value,LIMIT)
        for n in range(256,LIMIT+1):
            c,s,tile = boxed(f,p,n)
            if (n%1024==0 or n in (3687,4648)) and c!=rim_minimum(f,n)[0]:
                raise ArithmeticError(("border",w,n))
            yield w,n,c,None,s,tile,{"tile":tile}


def rows():
    offers = menu(LIMIT)
    with (js.ROOT/"joint-savings.tsv").open() as stream:
        archive = csv.DictReader(stream,delimiter="\t")
        for current in js.matched(discounts,limit=LIMIT,borders=borders):
            w,n,c,r,leaves,gain,rec,(s,x,p) = current
            field = "real" if w==1 else "complex"
            l = c-r
            a,b,tag = js.separate(c,r,js.trade(c,r,leaves,gain))
            start = a-b,b,tag
            old = None
            if n<=js.LIMIT:
                row = next(archive)
                if (field,n,c,r)!=(row["field"],int(row["order"]),int(row["control"]),
                                  int(row["control_products"])):
                    raise ArithmeticError("row mismatch")
                old = int(row["separate_linear"]),int(row["separate_products"]),"prior"
                start = max((old,start),key=lambda q:min((l-q[0])*r,(r-q[1])*l))
            start = adjust(n,w,l,r,start)
            plan = choose(offers[w],n,l,r,s,x,p,start)
            verify(current,plan,old)
            yield (field,n,s,rec["tile"],l,r,*plan),old
        if next(archive,None) is not None:
            raise ArithmeticError("unread earlier results")


def check(write=False):
    path = js.ROOT/"selected-pairs.tsv"
    with path.open("w" if write else "r") as stream:
        def record(*items):
            line = "\t".join(map(str,items))+"\n"
            if write:
                stream.write(line)
            elif stream.readline()!=line:
                raise ArithmeticError(("row mismatch",items[:2]))
        record("field","order","control_core","control_tile","control_linear",
               "control_products","linear","products","recipe")
        count = 0
        for row,prior_plan in rows():
            field,n,s,tile,l,r,a,b,name = row
            if n==256:
                scores = []
                improved = 0
            score = min((l-a)*r,(r-b)*l)
            if n!=256+len(scores) or not (0<a<l and 0<b<r):
                raise ArithmeticError(("invalid count",row))
            if prior_plan:
                previous = min((l-prior_plan[0])*r,(r-prior_plan[1])*l)
                if score<previous:
                    raise ArithmeticError("regression")
                improved += score>previous
            floor = 7 if n<6540 else 38
            if 10000*score<floor*l*r:
                raise ArithmeticError(("threshold",row))
            scores.append((Fraction(score,l*r),n))
            record(*row)
            count += 1
            if n in (js.LIMIT,LIMIT):
                print(field,n,"minimum",*min(scores),"median",*sorted(scores)[len(scores)//2],
                      "improved through 4096",improved,
                      "at least 1%",sum(100*x>=1 for x,_ in scores),flush=True)
            if n==LIMIT:
                print("from 6540",*min(p for p in scores if p[1]>=6540),flush=True)
        if count!=2*(LIMIT-255) or not write and stream.read(1):
            raise ArithmeticError("table length")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-table",action="store_true")
    check(parser.parse_args().write_table)
