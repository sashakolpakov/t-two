"""Construct simultaneous reductions in total operations and real products."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
from io import StringIO
from pathlib import Path

import lane_grid
import origin_prices
import path_depth
from joint_bound import discounts
from section_total import ceil


LIMIT = 4096
ROOT = Path(__file__).parent


def matched(discount_rule=discounts,*,limit=LIMIT,borders=None):
    """Keep the control's choices and collect independent sets of identical leaves."""
    old = origin_prices.PRIOR
    tables = origin_prices.build(old,limit)
    discount = tuple(discount_rule())

    def square(w,n):
        if w==1:
            return "real"
        a = tables["cartesian"][0].value[n]
        b = tables["encoded"][0].value[n]+9*n*n
        return "cartesian" if a<=b else "encoded"

    def visit(mode,n,k,num,leaves):
        """Return control charge, original map saving, further saving."""
        tab = tables[mode][k]
        w,code = tab.width,tab.path[n]
        if code==0:
            # A direct Cartesian product uses four real products and two merges.
            leaves[n,k] += num*w*w
            return num*w*(2*w*n-1)*n*n,0,0
        if code==1:
            c,x,y = visit("real",n,k,3*num,leaves)
            return c+num*(4 if mode=="encoded" else 5)*n*n,x,y
        if code==-1:
            t,u,h = ceil(n,3),ceil(n,2),ceil(n,6)
            c,x,y = visit(mode,t,k,15*num,leaves)
            d,a,b = visit(mode,h,k,60*num,leaves)
            return (c+d+w*num*(22*t*u+36*t*t),x+a+w*num*t*(2*u-t),y+b)
        share,index = divmod(code-2,len(old))
        d,r,a,e,q,z = old[index]
        v = ceil(n,d)
        paths = share*e*q
        gain,extra = discount[index]
        c,x,y = visit(mode,v,k,num*(r-4*paths),leaves)
        c += w*num*(a-share*z)*v*v
        x += w*num*gain*v*v
        y += w*num*extra*v*v
        if paths:
            # Build one representative and use its exact products per visit.
            sub = Counter()
            b,j,l = visit(mode,v,k+1,num*paths,sub)
            count = sum(m*4**(depth-k-1)*s**3 for (s,depth),m in sub.items())
            c += 3*b+2*count
            x += 3*j
            y += 3*l
            leaves.update(sub)
        return c,x,y

    def top(w,n,num,leaves):
        mode = square(w,n)
        c,x,y = visit(mode,n,0,num,leaves)
        return c+(9*num*n*n if mode=="encoded" else 0),x,y

    def records():
        with (ROOT/"practical-orders.tsv").open() as base,(ROOT/"sheared-orders.tsv").open() as ref:
            for row,rec in zip(csv.DictReader(base,delimiter="\t"),
                               csv.DictReader(ref,delimiter="\t"),strict=True):
                w = 1 if row["field"]=="real" else 2
                n,c,r,s,b = (int(row[f]) for f in ("order","control","control_products",
                                                   "control_core","control_tile"))
                if n<256:
                    continue
                if (row["field"],n,c,r)!=(rec["field"],int(rec["order"]),
                        int(rec["control"]),int(rec["control_and_matched_products"])):
                    raise ArithmeticError("inconsistent saved comparison")
                yield w,n,c,r,s,b,rec

    source = records() if borders is None else borders(tables)
    for w,n,c,r,s,b,rec in source:
        leaves = Counter()
        bill,gain,extra = top(w,s,1,leaves)
        core = bill,sum(m*4**k*j**3 for (j,k),m in leaves.items())
        if b:
            u,v,h = ceil(n,b),ceil(s,b),ceil(n-s,b)
            calls = h*(u*u+u*v+v*v)
            merges = calls-u*u-h*(u+v)
            t,x,y = top(w,b,calls,leaves)
            bill += t+w*(n*n+merges*b*b)
            gain += x
            extra += y
        products = sum(m*4**k*j**3 for (j,k),m in leaves.items())
        if (c!=bill or (r is not None and r!=products) or
                ("matched" in rec and int(rec["matched"])+gain!=c)):
            raise ArithmeticError(("control reconstruction",n,w,c,r,bill,products))
        yield w,n,c,products,leaves,gain+extra,rec,(s,c-core[0],products-core[1])


def select(c,r,offers):
    return max(offers,key=lambda row:(min((c-row[0])*r,(r-row[1])*c),-row[0],-row[1]))


def separate(c,r,offers):
    """Maximize the smaller of the relative linear and product reductions."""
    def score(row):
        a,b,_ = row
        return min((c-r-a+b)*r,(r-b)*(c-r)),-a,-b
    return max(offers,key=score)


def trade(c,r,leaves,gain):
    """Examine prefix substitutions in order of added cost per saved product."""
    changes = []
    for (v,k),count in leaves.items():
        if v<2:
            continue
        l = v//2
        saved = 4**k*l**3
        cost = 12*3**k*l*l-2*saved
        changes.append((Fraction(cost,saved),v,k,count,cost,saved))
    a,b = c-gain,r
    prefix = "leaf"
    for _,v,k,count,cost,saved in sorted(changes):
        # A total-cost reduction can still consume linear work.
        slope = cost*r+saved*c
        if slope>0:
            stop = ((c-a)*r-(r-b)*c)//slope
            if stop<count:
                for i in (max(stop,0),max(stop+1,0)):
                    yield a+i*cost,b-i*saved,prefix+f"/{v}.{k}.{i}"
                if cost>0:
                    return
        a += count*cost
        b -= count*saved
        prefix += f"/{v}.{k}.{count}"
    yield a,b,prefix


def constructions():
    """Yield a padded side and two (operations, products) pairs per recipe."""
    rows = tuple(path_depth.rows())
    if len(rows)!=56:
        raise ArithmeticError("missing bases")
    for row in rows:
        for i in range(7):
            for v in range(3,16):
                if row[0]*(v<<i)>LIMIT:
                    break
                n,x,y = path_depth.price(row,i,1,v//2,v%2)
                yield n,x,y,f"path/{row[0]}/{row[1]}/{i}/{v}"
    for t in range(10,23):
        for k in range(3,10):
            if 2*(k*t*t-4*t)>LIMIT:
                break
            def cuts():
                yield 0,1,1,True
                for a in range(1,5):
                    for b in range(a,t-1):
                        yield 1,a,b,True
                        if a+b<t-1:
                            yield 1,a,b,False
            for h,a,b,nested in cuts():
                n,x,y = lane_grid.price(t,k,h,a,b,nested)
                if n<=LIMIT:
                    yield n,x[::-1],y[::-1],f"cycle/{t}/{k}/{h}/{a}/{b}/{int(nested)}"


def padded():
    """For each side carry all nondominated offers from larger sides."""
    bills = [[],[[] for _ in range(LIMIT+1)],[[] for _ in range(LIMIT+1)]]
    for n,x,y,tag in constructions():
        for w,(c,r) in enumerate((x,y),1):
            bills[w][n].append((c,r,tag))
    for rows in bills[1:]:
        kept = []
        for n in range(LIMIT,0,-1):
            if rows[n]:
                # Smaller linear and product counts imply smaller total as well.
                frontier = []
                for row in sorted(kept+rows[n],key=lambda q:(q[0]-q[1],q[1],q[2])):
                    if not frontier or frontier[-1][1]>row[1]:
                        frontier.append(row)
                kept = frontier
            rows[n] = kept
    return bills


def results():
    bills = padded()
    for w,n,c,r,leaves,gain,rec,(s,extra,products) in matched():
        leaves_changed = list(trade(c,r,leaves,gain))
        leaf = select(c,r,leaves_changed)
        choices = [*leaves_changed,(int(rec["reoptimized"]),int(rec["reoptimized_products"]),"prior")]
        choices.extend(bills[w][n])
        if s<n:
            for a,b,name in bills[w][s]:
                choices.append((a+extra,b+products,"core/"+name))
        best = select(c,r,choices)
        yield w,n,c,r,leaf,best,separate(c,r,choices)


def check(write=False):
    out = StringIO()
    put = csv.writer(out,delimiter="\t",lineterminator="\n").writerow
    put(("field","order","control","control_products","leaf_total","leaf_products",
         "leaf_choice","selected_total","selected_products","choice",
         "separate_linear","separate_products","separate_choice"))
    position = [0,256,256]
    stats = [[],[],[]]
    other = [[],[],[]]
    for w,n,c,r,leaf,best,sep in results():
        if n!=position[w]:
            raise ArithmeticError(("order",w,n))
        position[w] += 1
        a,b,tag = best
        for plan,ppm in ((leaf,500 if w==1 else 350),(best,560 if w==1 else 390)):
            x,y,_ = plan
            if not (0<y<x and 10**6*(c-x)>=ppm*c and 10**6*(r-y)>=ppm*r):
                raise ArithmeticError(("joint threshold",n,w,x,y))
        if not n&(n-1):
            if (10000*(c-a)<49*c or 10000*(r-b)<249*r):
                raise ArithmeticError(("powers",w,n))
        ratio = min(Fraction(c-a,c),Fraction(r-b,r))
        stats[w].append((ratio,n))
        total,products,rule = sep
        linear = total-products
        frac = min(Fraction(c-r-linear,c-r),Fraction(r-products,r))
        if linear<=0 or products<=0 or 10**6*frac<(560 if w==1 else 380):
            raise ArithmeticError(("separate threshold",n,w,frac))
        other[w].append((frac,n))
        put(("real" if w==1 else "complex",n,c,r,*leaf,*best,linear,products,rule))
    for w in (1,2):
        if position[w]!=LIMIT+1:
            raise ArithmeticError("missing orders")
        rows = sorted(stats[w])
        print("width",w,"minimum",*rows[0],"median",*rows[len(rows)//2],
              "both at least 1%",sum(100*x>=1 for x,_ in rows))
        rows = sorted(other[w])
        print("separate",w,"minimum",*rows[0],"median",*rows[len(rows)//2],
              "both at least 1%",sum(100*x>=1 for x,_ in rows))
    table = ROOT/"joint-savings.tsv"
    data = out.getvalue().encode()
    if write:
        table.write_bytes(data)
    elif table.read_bytes()!=data:
        raise ArithmeticError("joint-savings.tsv differs")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-table",action="store_true")
    check(parser.parse_args().write_table)
