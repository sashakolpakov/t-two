"""Arithmetic comparison with the 179-step control, including every small order.

The table contains complete operation and variable product counts. The
large-order bridge uses double-lift.md with exactly the same control.
"""
import argparse
from array import array
from csv import DictReader, writer
from fractions import Fraction
from io import StringIO
from pathlib import Path

import binary_fringe as fringe
import cartesian_transfer
import cropped_maps
import four_reuse
import hk_gauge
import mixed_binary
import orbit_share
import origin_prices
import shared_lift
import small_shared
from batch_only import BASES, density
from grid_isolation import boxed
from path_prices import endpoints
from practical_bases import LITA
from section_total import ceil
from weighted_cover import Prices, rim_minimum


LIMIT = 4096
EXTRA = 256


def revised():
    original, _, expanded = origin_prices.menus()
    data = list(expanded)
    pos = len(original)
    for i, (_, _, _, base, j) in enumerate(BASES):
        if base>=10:
            d,r,a,e,q,rebate = data[pos]
            if d!=base*2**j or r!=q*(LITA[base][0]+6):
                raise ArithmeticError("free-origin menu index")
            gain = shared_lift.saving(base)+orbit_share.saving(base)
            data[pos] = d,r,a-4**j*gain,e,q,rebate
            pos += 1
        elif 3<=base<=8:
            d,r,a,e,q,rebate = data[i]
            rank,gates,scales = small_shared.SHARED[base]
            linear = four_reuse.MAPS if base==4 else gates+scales
            h = 4**j
            new = h*linear+4*rank*(q-h)+3*j*d*d//4
            if e or r!=q*rank or new>=a:
                raise ArithmeticError("small square change")
            data[i] = d,r,new,e,q,rebate
        elif base in (1,2):
            d,r,a,e,q,rebate = data[i]
            depth = j+int(base==2)
            if depth>=3:
                if (d,r,a,e)!=(2**depth,7**depth,4*(7**depth-4**depth)+3*depth*4**(depth-1),0):
                    raise ArithmeticError("binary base price")
                data[i] = d,r,a-2*4**(depth-3),e,q,rebate
    if pos!=len(data):
        raise ArithmeticError("menu coverage")
    return tuple(data)


def options(n,w,f,rank):
    """Nonrecursive extra choices. Report real arithmetic and real products."""
    factor = 1 if w==1 else 3
    for a,b,tag in fringe.fringes(n):
        i,j,k,h = map(int,tag.split("/")[1:])
        s = k*2**j
        r = 7**i*(7**j*k**3+(s+h)**3-s**3)
        yield a if w==1 else b,tag,factor*r
    for j in range(1,fringe.DEPTH+1):
        price = fringe.crop(n,j,w)
        k = ceil(n,2**j)
        side = 2**j*k
        external = 3*j*side**2//4
        inner = 3*(7**j-4**j)*k*k
        forwards = w*external + factor*inner + (4*side**2 if w==2 else 0)
        r,rem = divmod(price+w*n*n-forwards,2)
        if rem or r%factor:
            raise ArithmeticError("cropped product count")
        yield price, f"crop/{j}", r
    if w==1:
        return
    for price,tag in cartesian_transfer.options(n,f):
        if tag.startswith("binary-"):
            j = int(tag[-1])
            r = 7**j*rank[ceil(n,2**j)]
        elif tag=="rectangular":
            r = 15*(rank[ceil(n,3)]+4*rank[ceil(n,6)])
        elif tag=="leading cube":
            r = n**3-(n//2)**3
        else:
            raise ArithmeticError(tag)
        yield price,tag.replace(" ","-"),3*r


def records(menu,extras,shifted=None):
    hk = (hk_gauge.INPUTS,hk_gauge.OUTPUT) if extras else (22,21)
    tables = origin_prices.build(menu,LIMIT,hk_maps_cost=hk)
    real,complex_ = endpoints(tables)
    count = origin_prices.plans(menu,tables,hk_maps_cost=hk)
    rr = [0]+[count(1,n,(real.value[n],n,0)) for n in range(1,EXTRA+1)]
    for w,table in enumerate((real,complex_),1):
        choices = [(0,"empty",0)]
        for n in range(1,LIMIT+1):
            price = table.value[n]
            row = price,"core",count(w,n,(price,n,0))
            if shifted and (n,w) in shifted:
                row = min(row,shifted[n,w])
            if extras and n<=EXTRA:
                row = min(row,*options(n,w,real.value,rr))
            choices.append(row)
        # Either side can pad a core to the next size and pay that full bill.
        # Some fringe choices become available only on even sides.
        larger = LIMIT
        for n in range(LIMIT-1,0,-1):
            if choices[n][0]>choices[larger][0]:
                c,tag,p = choices[larger]
                choices[n] = c,f"pad/{larger}/{tag}",p
            else:
                larger = n
        values = array("Q",(p for p,_,_ in choices))
        if any(u>v for u,v in zip(values,values[1:])):
            raise ArithmeticError("nonmonotone core prices")
        core = Prices(w,values,None)
        bound = density(values,LIMIT)
        for n in range(1,LIMIT+1):
            cost,s,b = boxed(core,bound,n)
            if n<=EXTRA or n%256==0:
                if rim_minimum(core,n)[0]!=cost:
                    raise ArithmeticError(("independent border",n))
            c,kind,r = choices[s]
            t,kind2,p = choices[b]
            if b:
                c += w*n*n
                for x,y,z in ((n,n-s,n),(n-s,s,n),(s,s,n-s)):
                    blocks = ceil(x,b)*ceil(z,b)
                    m = ceil(y,b)
                    c += blocks*(m*t+(m-1)*w*b*b)
                    r += blocks*m*p
            if c!=cost or not 0<r<c+1:
                raise ArithmeticError(("price reconstruction",n,c,cost))
            yield w,n,cost,r,s,b,kind,kind2


def check(emit=False):
    # Build the small incomplete-layer offers before the two price tables.
    menu = revised()
    shifted = cropped_maps.prepare(menu,LIMIT,EXTRA)
    mixed_binary.local()
    tapes = [mixed_binary.encoder(s) for s in range(3)]
    reverse = [mixed_binary.verify(s,t) for s,t in enumerate(tapes)]
    if reverse != [605,605,606]:
        raise ArithmeticError("mixed map")
    mixed_binary.contraction(tapes)
    fringe.corrections()
    fringe.crop_support()
    cartesian_transfer.gauss()
    cartesian_transfer.fringe()
    out = StringIO()
    put = writer(out,delimiter="\t",lineterminator="\n").writerow
    put(("field","order","control","revised","saved","control_products",
         "revised_products","control_core","control_tile","core","tile","core_choice","tile_choice"))
    margins = {1:[],2:[]}
    with Path(__file__).with_name("double-lift.tsv").open() as f:
        reference = {(row["field"],int(row["order"])):int(row["control"])
                     for row in DictReader(f,delimiter="\t") if int(row["order"])<=LIMIT}
    if not reference:
        raise ArithmeticError("missing control overlap")
    before = records(origin_prices.PRIOR,False)
    after = records(menu,True,shifted)
    for old,new in zip(before,after,strict=True):
        w,n,c,r,s,b,_,_ = old
        _,_,d,u,y,g,name,tile = new
        if old[:2]!=new[:2] or d>c:
            raise ArithmeticError(("comparison",old,new))
        margins[w].append((Fraction(c-d,c),n))
        field = "real" if w==1 else "complex"
        if reference.pop((field,n),c)!=c:
            raise ArithmeticError(("prior control differs",field,n))
        put((field,n,c,d,c-d,r,u,s,b,y,g,name,tile))
        if n in (44,46,48,50,64,128,152,224,256,512,1024,2048,4096):
            print(field,n,c,d,c-d,r,u,round(100*(c-d)/c,6),name,flush=True)
    if reference:
        raise ArithmeticError(("unchecked control rows",reference))
    for w,start in ((1,46),(2,12)):
        a = margins[w]
        ties = [n for x,n in a if x==0]
        print(w,"ties",ties)
        print(w,"ranges",[(hi,min(t for t in a if start<=t[1]<=hi))
                          for hi in (256,1024,2048,LIMIT)])
        print(w,"counts",[(hi,sum(x>=Fraction(1,100) for x,n in a if n<=hi))
                          for hi in (256,1024,2048,LIMIT)])
        if len(a)!=LIMIT or max(ties)!=start-1:
            raise ArithmeticError((w,"coverage"))
        expected = (Fraction(1152,9288517),193) if w==1 else (Fraction(513445,1954794159),4096)
        if min(t for t in a if t[1]>=start)!=expected:
            raise ArithmeticError((w,"minimum saving"))
        stop = 3687 if w==1 else 3655
        bridge = min(t for t in a if start<=t[1]<=stop)
        if bridge!=(expected if w==1 else (Fraction(71491,222478961),3145)):
            raise ArithmeticError((w,"minimum before grid guarantee"))
        print(w,"minimum through",stop,bridge)
        counts = tuple(sum(100*x>=1 for x,n in a if n<=stop)
                       for stop in (EXTRA,1024,2048,LIMIT))
        if counts!=((117,167,260,538) if w==1 else (116,156,237,409)):
            raise ArithmeticError((w,"one percent count"))
        practical = sorted(t for t in a if t[1]>=EXTRA)
        print(w,"throughout 256..4096 minimum, median, maximum",
              practical[0],practical[len(practical)//2],practical[-1])
    path = Path(__file__).with_name("practical-orders.tsv")
    if emit:
        path.write_bytes(out.getvalue().encode())
    elif path.read_bytes()!=out.getvalue().encode():
        raise ArithmeticError("practical-orders.tsv differs")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-table",action="store_true")
    check(parser.parse_args().write_table)
