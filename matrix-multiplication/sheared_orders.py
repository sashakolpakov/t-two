"""Matched reprice of the chosen control, then independent optimization."""
import argparse
import csv
from array import array
from fractions import Fraction
from io import StringIO
from pathlib import Path

import binary_fringe
import cropped_maps
import origin_prices
from pinned_prices import sheared
from practical_orders import EXTRA, LIMIT, records
from section_total import ceil


def cuts(t):
    """Factor the inner side as 2^i times (2^j k + h), h positive."""
    for i in range(6):
        m = 2**i
        v,rem = divmod(t,m)
        if rem:
            continue
        for j in range(1,6):
            for k in range(1,1+(v-1)//2**j):
                s = 2**j*k
                h = v-s
                ext = 3*(i*t*t+j*(m*s)**2)//4
                pairs = (3**j-2**j)*k*h
                inner = 3*((7**i-4**i)*v*v + 7**i*((7**j-4**j)*k*k+pairs))
                rank = 7**i*(7**j*k**3+v**3-s**3)
                forms = 7**i*(7**j*k*k+v*v-s*s+pairs)
                if 3*forms!=3*t*t+inner:
                    raise ArithmeticError("direction count")
                yield cropped_maps.Charges(ext+inner,ext,t*t,4*t*t,inner,
                                           4*forms,3*forms,rank),(i,j,k,h)


def include_faces(menu,shifted):
    """Move the two interior changes ahead of an outer LITA triple."""
    rows = [(a,row) for a,row in enumerate(menu) if row[0]>=10 and row[4]==1]
    if len(rows)!=56:
        raise ArithmeticError("LITA rows")
    for t in range(3,LIMIT//10+1):
        direct = {tag:(a,b) for a,b,tag in binary_fringe.fringes(t)
                  if not tag.endswith("/0")}
        chosen = []
        for c,(i,j,k,h) in sorted(cuts(t),key=lambda item:item[0].rank):
            real = c.real+2*c.rank-t*t
            cart = 2*c.external+c.early+3*c.internal+6*c.rank-2*t*t
            if direct.pop(f"face/{i}/{j}/{k}/{h}")!=(real,cart):
                raise ArithmeticError("standalone face price")
            # At fixed t the remaining coefficients are fixed or increasing
            # in internal work. The scan is in increasing product count.
            if any(a.external<=c.external and a.internal<=c.internal for a in chosen):
                continue
            chosen.append(c)
            for index,row in rows:
                n = row[0]*t
                if n>LIMIT:
                    continue
                a,b,r,rule = cropped_maps.lifted_price(row,t,c)
                tag = f"inside/{index}/{i}/{j}/{k}/{h}"
                for w,entry in ((1,(a,tag,r)),(2,(b,tag+f"/{rule}",3*r))):
                    if (n,w) not in shifted or entry<shifted[n,w]:
                        shifted[n,w] = entry
        if direct:
            raise ArithmeticError("omitted cut")


def matched(menu):
    """Replay the exact chosen control tree, changing only its maps."""
    old = origin_prices.PRIOR
    tables = origin_prices.build(old,LIMIT)
    count = origin_prices.plans(old,tables)
    for a,b in zip(old,menu[:len(old)],strict=True):
        if a[:2]!=b[:2] or a[3:]!=b[3:]:
            raise ArithmeticError("rank or path changed")

    def discount(mode,n,k):
        table = tables[mode][k]
        w,code = table.width,table.path[n]
        if code==0:
            return 0
        if code==1:
            return 3*discount("real",n,k)
        if code==-1:
            x,y,h = ceil(n,3),ceil(n,2),ceil(n,6)
            return w*x*(2*y-x)+15*(discount(mode,x,k)+4*discount(mode,h,k))
        share,index = divmod(code-2,len(old))
        d,r,a,e,q,_ = old[index]
        v = ceil(n,d)
        paths = share*e*q
        saved = w*(a-menu[index][2])*v*v+(r-4*paths)*discount(mode,v,k)
        if paths:
            saved += 3*paths*discount(mode,v,k+1)
        return saved

    def square(w,n):
        if w==1:
            return discount("real",n,0)
        c = tables["cartesian"][0].value[n]
        e = tables["encoded"][0].value[n]+9*n*n
        return discount("cartesian" if c<=e else "encoded",n,0)

    savings = array("Q")
    with Path(__file__).with_name("practical-orders.tsv").open() as source:
        for row in csv.DictReader(source,delimiter="\t"):
            w = 1 if row["field"]=="real" else 2
            n,c,r,s,b = (int(row[f]) for f in ("order","control","control_products",
                                               "control_core","control_tile"))
            if count(w,n,(c,s,b))!=r:
                raise ArithmeticError("control product count")
            gain = square(w,s)
            if b:
                x,y,z = ceil(n,b),ceil(s,b),ceil(n-s,b)
                gain += z*(x*x+x*y+y*y)*square(w,b)
            savings.append(gain)
    return savings


def check(emit):
    import gc
    menu = sheared()
    binary_fringe.corrections()
    shifted = cropped_maps.prepare(menu,LIMIT,EXTRA)
    include_faces(menu,shifted)
    same = matched(menu)
    gc.collect()
    out = StringIO()
    put = csv.writer(out,delimiter="\t",lineterminator="\n").writerow
    put(("field","order","control","matched","control_and_matched_products",
         "reoptimized","reoptimized_products","core","tile","core_choice","tile_choice"))
    stats = {}
    source = Path(__file__).with_name("practical-orders.tsv")
    with source.open() as f:
        old = csv.DictReader(f,delimiter="\t")
        for row,gain,entry in zip(old,same,records(menu,True,shifted),strict=True):
            w,n,c,p,s,b,kind,other = entry
            field = "real" if w==1 else "complex"
            v,r = int(row["control"]),int(row["control_products"])
            if (n!=int(row["order"]) or row["field"]!=field or c>v-gain
                    or c>int(row["revised"])):
                raise ArithmeticError(("matched comparison",n,field,c,v-gain))
            put((field,n,v,v-gain,r,c,p,s,b,kind,other))
            stats.setdefault(field,[]).append((v,gain,v-c,p-r))
            if n in (128,230,256,512,768,1024,1312,1536,2048,3072,3920,4096):
                print(field,n,v,v-gain,r,c,p,kind,flush=True)
    for field,values in stats.items():
        if len(values)!=LIMIT:
            raise ArithmeticError("order coverage")
        real = field=="real"
        w = 1 if real else 2
        if min(d-2*w*n*n for n,(_,d,_,_) in enumerate(values,1) if n>=256)<0:
            raise ArithmeticError("matched savings")
        # From the next side onward double-lift.md proves at least 0.1%.
        start,stop = (194,3687) if real else (12,3656)
        low = min((Fraction(d,v),n) for n,(v,_,d,_) in enumerate(values,1)
                  if start<=n<=stop)
        expect = (Fraction(35821205,26989867696),3473) if real else (
            Fraction(72253440,87088006913),3589)
        if low!=expect or low[0]<(Fraction(1,1000) if real else Fraction(829,10**6)):
            raise ArithmeticError(("bridge",field,low))
        if sum(100*d>=v for v,_,d,_ in values[255:])!=(625 if real else 624):
            raise ArithmeticError("one percent count")
        if sum(j<0 for _,_,_,j in values[255:])!=(845 if real else 820):
            raise ArithmeticError("product reduction count")
        for n in (256,512,1024,2048,4096):
            if values[n-1][1]!=2880*w*(n//32)**2:
                raise ArithmeticError(("base-32 step",n,field))
        for l,h in ((256,4096),(256,1024),(256,2047),
                    (start,stop)):
            for i in (1,2):
                a = sorted((Fraction(row[i],row[0]),n)
                           for n,row in enumerate(values,1) if l<=n<=h)
                print(field,l,h,i,"min",a[0],"median",a[len(a)//2],"max",a[-1],
                      "one percent",sum(100*t>=1 for t,n in a))
    path = Path(__file__).with_name("sheared-orders.tsv")
    if emit:
        path.write_bytes(out.getvalue().encode())
    elif path.read_bytes()!=out.getvalue().encode():
        raise ArithmeticError("sheared-orders.tsv differs")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-table",action="store_true")
    check(parser.parse_args().write_table)
