"""Price mixed scalar gates and late reconstruction at practical orders.

Run python3 -B -S polynomial_prices.py to reproduce both saved tables.
All comparisons use real scalar gates, including for complex data.
"""
from array import array
import csv
from io import StringIO
from pathlib import Path
from sys import argv

from batch_only import density
from cycle_weights import cost
from grid_isolation import boxed
from interleaved import BASE, paired, plans
from retained_orders import squares
from section_total import ceil
from weighted_cover import Prices

HERE = Path(__file__).resolve().parent
ORDERS = range(2048,16385,1024)


def costs(n,mode,weight,rule,real=None,k=0):
    """179 steps with the path recurrence, optionally pairing real leaves."""
    deep = costs(ceil(n,10),mode,weight,rule,real,k+1) if n>1 else {}
    t,m = 4**k,3**k
    a = 1+(mode!=0)
    f = array("Q",[0])
    lo = 1
    while lo<=n:
        hi = min(n,lo+8191,2*lo-2) if lo>1 else 1
        if lo>1:
            sq,_ = squares(lo,hi,f,deep[k+1],a,m)
        for v in range(lo,hi+1):
            area = v*v
            val = (1+weight)*t*a*a*v**3-m*a*area
            if mode==0 and v>=2 and rule!="original":
                h,z = paired(v,k,0,1)
                if rule=="free_return":
                    h -= 2*(k*m//3)*v+2*m*area
                val += min(0,h-weight*z)
            if mode:
                alt = 3*real[k][v]+m*(6-mode)*area
                val = min(val,alt) if mode==1 else alt
            if v>1:
                x,y,z = ceil(v,3),ceil(v,2),ceil(v,6)
                val = min(val,sq[v-lo],15*f[x]+60*f[z]+a*m*x*(22*y+36*x))
            if val<f[-1]:
                raise ArithmeticError(("nonmonotone",mode,k,v))
            f.append(val)
        lo = hi+1
    deep[k] = f
    return deep


def controls(weight,rule):
    nmax = max(ORDERS)
    f = costs(nmax,0,weight,rule)
    a = costs(nmax,1,weight,rule,f)[0]
    b = costs(nmax,2,weight,rule,f)[0]
    z = array("Q",(min(x,y+9*n*n) for n,(x,y) in enumerate(zip(a,b,strict=True))))
    out = {}
    for w,F in ((1,f[0]),(2,z)):
        low = density(F,nmax)
        for n in ORDERS:
            out[w,n] = boxed(Prices(w,F,None),low,n)[0]
    return out


def batch(l,r,v,w,n,m):
    """Send the two correction vectors through the entire cheapest test slot."""
    d = v//2
    outputs = w*(n//v)**2
    terms = r//v**3
    forward = (l-r)//(v*v)+outputs
    if (terms*v**3!=r or (forward-outputs)*v*v!=l-r or n%v or m>terms):
        raise ArithmeticError("nonuniform leaf dimensions")
    h = terms*d*v*v+2*m*v*(d-1)+2*v*(forward//3+terms-outputs)+2*w*n*n
    z = terms*d*v*v-2*m*d*v
    return l+h,r-z


def candidates(n,w):
    """Exact covers only. A schedule is (L,R,tag,sequence of available changes)."""
    q = 1 if w==1 else 3
    for t in (16,32):
        size,rank,*gates = cost(t)
        a = sum(gates)
        for j in range(4):
            v,f = divmod(n,size)
            if not f and 3<=v<=16:
                tag = f"cycle/{t}/{j}/{v}"
                r = q*rank*v**3
                l = ((a+rank*(v-1))*v*v if w==1 else
                     (2*a+rank*(3*v+1))*v*v+9*n*n)
                count = rank//7**j
                u,odd = divmod(v,2)
                z = q*7**j*u**3
                h = 3*(q*7**j*(3*u*u+odd*u)+w*4**j*(u*u-odd*u))-z
                yield l,r,tag+"/binary",((count,h,z),)
                yield l,r,tag+"/paired",((count,*paired(v,0,j,w)),)
                yield *batch(l,r,v,w,n,q*rank),tag+"/full",()
            a,rank,size = 4*a+12*rank+3*size*size,7*rank,2*size

    for a in range(14,51,2):
        for b in range(a,51,2):
            for j in range(5):
                v,f = divmod(n,(a*b)<<j)
                if f or not 3<=v<=16:
                    continue
                for pa,pb in ((1,1),(1,0),(0,1),(0,0)):
                    tag = f"axes/{a}/{b}/{pa}/{pb}/{j}/{v}"
                    l,r,changes = plans(a,b,pa,pb,j,v,w)[0]
                    yield l,r,tag+"/binary",changes
                    mix = tuple((c,*paired(v,2-i,j,w)) for i,(c,_,_) in enumerate(changes))
                    yield l,r,tag+"/paired",mix
                    m = q*7**j
                    for axis in ((a,pa),(b,pb)):
                        rank,paths,_ = BASE[axis]
                        m *= rank-paths
                    yield *batch(l,r,v,w,n,m),tag+"/full",()


def prefixes(items,budget=None):
    """Emit all endpoints or the last admissible integer in each segment."""
    for l,r,tag,steps in items:
        if budget is None or l+r<=budget:
            yield l,r,tag
        for c,h,z in steps:
            k = c
            if budget is not None and h>z:
                k = min(c,max(0,(budget-l-r)//(h-z)))
            l += k*h
            r -= k*z
            tag += f"/{k}"
            if budget is None or l+r<=budget:
                yield l,r,tag
            if k<c:
                break


def saving(old,new):
    return 10**6*(old-new)//old


def baseline():
    base = {}
    with (HERE/"selected-pairs.tsv").open() as stream:
        for row in csv.DictReader(stream,delimiter="\t"):
            n = int(row["order"])
            if n in ORDERS:
                w = 1 if row["field"]=="real" else 2
                base[w,n] = int(row["control_linear"]),int(row["control_products"])
    return base


def emit():
    base = baseline()
    check = {}
    with (HERE/"price-controls.tsv").open() as stream:
        for line in list(stream)[1:]:
            w,n,p,q,c,_,_ = map(int,line.split())
            if p==1 and n in ORDERS:
                check[w,n,q] = c
    one,two = StringIO(),StringIO()
    print("width order menu L R new_L new_R linear_ppm products_ppm total_ppm schedule"
          .replace(" ","\t"),file=one)
    print("width order weight original paired free_return new_L new_R new_price "
          "paired_gain_ppm free_return_gain_ppm schedule".replace(" ","\t"),file=two)
    for weight in (1,4,8):
        original,local,free = (controls(weight,s) for s in ("original","local","free_return"))
        for w in (1,2):
            for n in ORDERS:
                row = w,n
                L,R = base[row]
                p,q,f = original[row],local[row],free[row]
                if not (f<=q<=p and check.get((w,n,weight),p)==p):
                    raise ArithmeticError(("reference",row,weight))
                items = list(candidates(n,w))
                if weight==1:
                    if p!=L+R or f!=p:
                        raise ArithmeticError(("reference cost",row))
                    budget = 99*p//100
                    for family in ("binary","both"):
                        use = [i for i in items if family=="both" or i[2].endswith("binary")]
                        l,r,tag = min(prefixes(use,budget),key=lambda i:(i[1],i[0]))
                        target = 100000 if n<=9216 else 50000
                        if (n & (n-1))==0:
                            target = 115000 if family=="both" else 113000
                        if l+r>budget or saving(R,r)<target:
                            raise ArithmeticError(("budget",row,tag,saving(R,r),target))
                        print(w,n,family,L,R,l,r,saving(L,l),saving(R,r),saving(p,l+r),
                              tag,file=one,sep="\t")
                l,r,tag = min(prefixes(items),key=lambda i:(i[0]+weight*i[1],i[1]))
                val = l+weight*r
                print(w,n,weight,p,q,f,l,r,val,saving(q,val),saving(f,val),tag,
                      file=two,sep="\t")
    return one.getvalue(),two.getvalue()


if __name__=="__main__":
    if argv[1:] not in ([],["--write"]):
        raise SystemExit("usage: polynomial_prices.py [--write]")
    for out,content in zip(("product-budget.tsv","polynomial-prices.tsv"),emit(),strict=True):
        file = HERE/out
        if argv[1:]:
            file.write_bytes(content.encode())
        if file.read_bytes()!=content.encode():
            raise ArithmeticError(("stale receipt",file))
        print(out,len(content.splitlines())-1,"records checked")
