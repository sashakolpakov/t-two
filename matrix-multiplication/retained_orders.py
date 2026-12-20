"""Certify retained savings for every tied minimum of the 179-step reference."""
from array import array
from collections import Counter
from functools import lru_cache
from fractions import Fraction
from heapq import merge
from math import inf

from batch_only import BASES
from joint_savings import trade
from live_fibres import compact

from origin_prices import PRIOR
from section_total import ceil
from select_pairs import adjust, choose, discounts, menu
from shear_potential import rows
from triangle_exchange import exchange, front

MENU = tuple((d,r,a,e*q,z,x+y) for (d,r,a,e,q,z),(x,y) in
             zip(PRIOR,discounts(),strict=True))
MAPS = {n:(r,c) for n,p,r,c,e in rows() if p}
DIRECT, SPLIT, RECT = 1,2,4
RULES = tuple((*row,8<<(2*i)) for i,row in enumerate(MENU))


class CodeBook:
    def __init__(self):
        self.index = {}
        self.keys = []

    def encode(self,mask):
        if mask not in self.index:
            self.index[mask] = len(self.keys)
            self.keys.append(mask)
        return self.index[mask]


def squares(lo,hi,price,deep,w,alpha):
    """Store each step at the right endpoint of its constant-price interval."""
    length = hi-lo+1
    costs = [inf]*length
    codes = [0]*length
    for d,r,a,u,z,_,flag in RULES:
        for v in range(ceil(lo,d),ceil(hi,d)+1):
            end = min(v*d,hi)-lo
            area = w*alpha*v*v
            sub = price[v]
            value = r*sub+a*area
            key = flag
            if u:
                diff = u*(deep[v]-4*sub)-z*area
                if diff<0:
                    value += diff
                    key = flag<<1
                elif diff==0:
                    key |= flag<<1
            if value<costs[end]:
                costs[end],codes[end] = value,key
            elif value==costs[end]:
                codes[end] |= key
    cost,mask = inf,0
    for i in range(length-1,-1,-1):
        if costs[i]<cost:
            cost,mask = costs[i],codes[i]
        elif costs[i]==cost:
            mask |= codes[i]
        costs[i],codes[i] = cost,mask
    return costs,codes


def build(book,n,mode,real=None,k=0):
    """Keep all ties by a union of the masks attaining the same price."""
    w = 1+(mode!=0)
    alpha = 3**k
    beta = 2*(4**k-alpha)
    levels = build(book,ceil(n,10),mode,real,k+1) if n>1 else {}
    deep = levels[k+1][0] if n>1 else None
    price = array("Q",[0])
    codes = array("B",[0])
    lo = 1
    while lo<=n:
        hi = min(n,lo+8191,2*lo-2) if lo>1 else 1
        if lo>1:
            cost,mask = squares(lo,hi,price,deep,w,alpha)
        for s in range(lo,hi+1):
            value = (alpha*w*(2*w*s-1)+beta*w*w*s)*s*s
            key = DIRECT
            if mode:
                offer = 3*real[k][0][s]+alpha*(4 if mode==2 else 5)*s*s
                if mode==2 or offer<value:
                    value,key = offer,SPLIT
                elif value==offer:
                    key |= SPLIT
            if s>1:
                x,y,t = ceil(s,3),ceil(s,2),ceil(s,6)
                offer = 15*price[x]+60*price[t]+w*alpha*x*(22*y+36*x)
                if offer<value:
                    value,key = offer,RECT
                elif offer==value:
                    key |= RECT
                if cost[s-lo]<value:
                    value,key = cost[s-lo],mask[s-lo]
                elif cost[s-lo]==value:
                    key |= mask[s-lo]
            if value<price[-1] or not key:
                raise ArithmeticError(("monotonicity or missing branch",mode,k,s))
            price.append(value)
            codes.append(book.encode(key))
        lo = hi+1
    levels[k] = price,codes
    return levels


def choices(mask):
    while mask:
        step = mask&-mask
        yield step
        mask -= step


def public(tables,w,s):
    if w==1:
        return tables[0][0][0][s],(0,)
    a = tables[1][0][0][s]
    b = tables[2][0][0][s]+9*s*s
    return min(a,b),((1,) if a<b else (2,) if b<a else (1,2))


def conservative(entries):
    low,high,saving,leaves = entries[0]
    for a,b,c,d in entries[1:]:
        low = min(low,a)
        high = max(high,b)
        saving = min(saving,c)
        leaves = leaves & d
    return low,high,saving,leaves


def records(book,tables):
    @lru_cache(maxsize=1024)
    def node(mode,k,s):
        key = book.keys[tables[mode][k][1][s]]
        return conservative([branch(mode,k,s,flag) for flag in choices(key)])

    def branch(mode,k,s,flag):
        w = 1+(mode!=0)
        if flag==DIRECT:
            r = 4**k*w*w*s**3
            return r,r,0,Counter({(s,k):w*w})
        if flag==SPLIT:
            work = [(3,0,k,s)]
            gain = 0
        elif flag==RECT:
            x,y,t = ceil(s,3),ceil(s,2),ceil(s,6)
            work = [(15,mode,k,x),(60,mode,k,t)]
            gain = w*x*(2*y-x)
        else:
            code,shared = divmod(flag.bit_length()-4,2)
            d,r,_,u,_,saving = MENU[code]
            u *= shared
            v = ceil(s,d)
            work = [(r-4*u,mode,k,v)]
            gain = w*v*v*saving
            if u:
                work.append((u,mode,k+1,v))
        low = high = 0
        leaves = Counter()
        for count,j,depth,t in work:
            a,b,c,groups = node(j,depth,t)
            low += count*a
            high += count*b
            gain += 3**(depth-k)*count*c
            for index,m in groups.items():
                leaves[index] += count*m
        return low,high,gain,leaves
    return node


def shifted(book,tables,mode,s):
    """Use a lift exchange on triangles. Also list whole groups of binary words."""
    w = 1+(mode!=0)
    q = 1 if mode==0 else 3

    def mask(k,v,m=mode):
        return book.keys[tables[m][k][1][v]]

    def single(k,v):
        z = mask(k,v)
        if z<8 or z.bit_count()>1:
            return None
        i,shared = divmod(z.bit_length()-4,2)
        _,r,_,b,j = BASES[i]
        if b<10:
            return None
        e = shared*PRIOR[i][3]
        return b,j,(r//7**j-4*e,e)

    outer = single(0,s)
    if not outer or outer[1]:
        return 0,[]
    a,_,parents = outer
    v = ceil(s,a)
    gain = 0
    groups = []
    for depth,count in enumerate(parents):
        if not count:
            continue
        child = single(depth,v)
        if not child:
            continue
        b,j,children = child
        if depth==0:
            gain = w*max(0,exchange(a,v,b,j))
        t = ceil(v,b<<j)
        u,f = divmod(t,2)
        for step,m in enumerate(children):
            k = depth+step
            if not m or not u or (mode and mask(k,t)!=SPLIT) or mask(k,t,0)!=DIRECT:
                continue
            saved = q*7**j*4**k*u**3
            linear = 3*3**k*(q*7**j*(3*u*u+f*u)+w*4**j*u*u)-saved
            groups.append((Fraction(linear,saved),count*m,linear,saved,(depth,step,b,j,t)))
    # Exchange with the entire outer suffix even when only some binary
    # axes agree. Pay for the remaining changes after the wider cut.
    left = single(0,v)
    right = single(1,v) if parents[1] else None
    if left and right and left[0]==right[0]:
        b = left[0]
        i,j = left[1],right[1]
        t = ceil(v,b<<i)<<i
        if t!=(ceil(v,b<<j)<<j):
            return gain,groups
        A,Z,D = front(a//2)
        F,K,E = front(b//2)
        r,linear = MAPS[a]
        m = r-parents[1]
        if r!=parents[0]+4*parents[1]:
            raise ArithmeticError("outer multiplicity")
        common = min(i,j)
        count = parents[0]*(i-common)+3*parents[1]*(j-common)
        cost = F*t*t+3*common*(b*t)**2//4
        widening = 3*count*(K-b*b)*t*t//4
        suffix = linear-r+a*a-A
        gain = max(gain,w*((m-Z)*cost-m*E*t*t-widening
                           -suffix*(K*t*t-v*v)-D*K*t*t-m*((b*t)**2-v*v)))
    return gain,groups


def bundles(L,R,g,groups):
    """Test the two integer prefixes nearest equal percentage savings."""
    products = 0
    for _,count,h,z,_ in sorted(groups):
        slope = h*R+z*L
        if slope>0:
            i = (g*R-products*L)//slope
            if i<count:
                for m in (max(0,i),max(0,i+1)):
                    yield g-m*h,products+m*z
                if h>0:
                    return
        g -= count*h
        products += count*z
    yield g,products


def factors():
    # Grids from construction 24 followed by zero or more binary levels.
    for t in range(6,23):
        rows,r,a = compact(24,t)
        z = t**3
        for d,rank,c,_,_,g in MENU:
            if (d not in (4,8,12,16,20) and d not in range(24,57,2)) or (d==4 and rank!=48):
                continue
            groups = ceil(rank,rows)
            x = d*z
            R = groups*r
            L = (c-g)*z*z+groups*a
            for i in range(5):
                if x>260000:
                    break
                yield x,R,L,d,t,i,rank
                L = 4*L+12*R+3*x*x
                R *= 7
                x *= 2


def grids(w,last):
    def items(k):
        for x,r,a,d,t,i,rank in options:
            n = k*x
            if 16384<=n<=last*11//10:
                products = r*k**3
                linear = (a+r*(k-1))*k*k
                if w==2:
                    products *= 3
                    linear = (2*a+r*(3*k+1))*k*k+9*n*n
                yield n,linear,products,(d,t,i,k,rank)
    options = sorted(factors(),reverse=True)
    yield from merge(*(items(k) for k in range(2,17)),reverse=True)


def reverse_blocks(tables,w,first,last):
    end = last
    while end>=first:
        _,modes = public(tables,w,end)
        def signature(t,modes):
            return tuple((tables[j][0][0][t],tables[j][0][1][t]) for j in modes)
        key = signature(end,modes)
        x = end
        while x>first:
            _,other = public(tables,w,x-1)
            if modes!=other or signature(x-1,modes)!=key:
                break
            x -= 1
        yield x,end,public(tables,w,x)[0],modes
        end = x-1



SCALE = 10**6


def rim_floor(tables,w,last):
    """Lower bound per unit of the three long face areas, given rim thickness."""
    h = last//8
    lower = array("Q",[2**64-1])*(h+1)
    for b in range(1,last+1):
        value = SCALE*public(tables,w,b)[0]
        for j in range(1,ceil(h,b)+1):
            x = min(j*b,h)
            lower[x] = min(lower[x],j*value//(b*b))
    for i in range(h-1,0,-1):
        lower[i] = min(lower[i],lower[i+1])
    return lower


def farthest(tables,w,last,floor,s,end,val):
    """Exclude thick rims from the right, even allowing ties."""
    # For all s' in [s,end], a positive thickness h costs at least
    # val + w*n² + floor[h]*(n²+n*s+s²)/SCALE at n=s'+h.
    hi = min(end//7,last-s)
    while hi>0:
        h = (hi*15+15)//16
        n = s+h
        up = public(tables,w,min(last,end+hi))[0]
        if (up-val-w*n*n)*SCALE>=(n*n+n*s+s*s)*floor[h]:
            break
        hi = h-1
    return min(last,end+hi)



def border_ties(f,w,floor,n,c):
    """Find every legal placement costing at most the recorded price."""
    if f[n]<=c:
        yield f[n],n,0,0
    todo = [(1,n//8)]
    while todo:
        lo,hi = todo.pop()
        s = n-hi
        fixed = f[s]+w*n*n
        if (c-fixed)*SCALE < (n*n+n*s+s*s)*floor[lo]:
            continue
        if lo<hi:
            mid = (lo+hi)//2
            todo.extend(((lo,mid),(mid+1,hi)))
            continue
        h = lo
        tiles = [(1,n)]
        while tiles:
            a,b = tiles.pop()
            x,y,z = ceil(n,b),ceil(s,b),ceil(h,b)
            calls = z*(x*x+x*y+y*y)
            merges = (z-1)*x*x+z*(x+y)*(y-1)
            cost = fixed+calls*f[a]+w*merges*a*a
            if cost>c:
                continue
            if a==b:
                yield cost,s,b,calls
            else:
                m = (a+b)//2
                tiles.extend(((a,m),(m+1,b)))


SMALL = 16384
LAST = 500000


def ratio(L,R,x,y):
    """Lower bound, in integer parts per million, for both percentage savings."""
    return min(SCALE*x//L,SCALE*y//R)


def small(book,tables,node):
    """Only use the stored control price as a candidate. Recheck its optimality."""
    from pathlib import Path
    import csv
    from interleaved import offered
    options = menu(SMALL)
    with Path(__file__).with_name("selected-pairs.tsv").open() as stream:
        records_in = csv.DictReader(stream,delimiter="\t")
        for w in (1,2):
            f = [0]
            ranks = [(0,0)]
            for s in range(1,SMALL+1):
                price,ms = public(tables,w,s)
                f.append(price)
                low,high,_,_ = conservative([node(m,0,s) for m in ms])
                ranks.append((low,high))
            floor = rim_floor(tables,w,SMALL)
            ties = rank_ties = 0
            counts = Counter()
            for n in range(256,SMALL+1):
                row = next(records_in)
                price = int(row["control_linear"])+int(row["control_products"])
                if n!=int(row["order"]) or row["field"]!=("real" if w==1 else "complex"):
                    raise ArithmeticError("table order")
                winners = list(border_ties(f,w,floor,n,price))
                if not winners or min(t[0] for t in winners)!=price:
                    raise ArithmeticError(("wrong price",w,n))
                ties += len(winners)>1
                seen = set()
                ppm = 890 if w==1 else 750
                if n>=4800:
                    ppm = 1175
                if n>=6540:
                    ppm = 11600 if w==1 else 11300
                if n&(n-1)==0:
                    ppm = max(ppm,2600 if n<4096 else 10000)
                for c,s,tile,calls in winners:
                    lo,hi = (ranks[s][i]+calls*ranks[tile][i] for i in (0,1))
                    seen.update((lo,hi))
                    L,R = c-lo,hi
                    _,ms = public(tables,w,s)
                    low,high,g,leaves = conservative([node(m,0,s) for m in ms])
                    add,groups = shifted(book,tables,ms[0],s) if len(ms)==1 else (0,[])
                    g += add
                    best = max((ratio(L,R,L-A+B,R-B),"leaf") for A,B,_ in trade(L+R,R,leaves,g))
                    if groups:
                        best = max(best,max((ratio(L,R,x,y),"bundle")
                                            for x,y in bundles(L,R,g,groups)))
                    if best[0]<ppm:
                        lin = f[s]-high
                        start = lin,low,"control"
                        a,b,_ = choose(options[w],s,lin,low,s,0,0,start)
                        best = max(best,(ratio(L,R,lin-a,low-b),"pairs"))
                    if best[0]<ppm:
                        a,b,_ = adjust(s,w,lin,low,start)
                        best = max(best,(ratio(L,R,lin-a,low-b),"cycle"))
                    if best[0]<ppm and n>=3500:
                        best = max(best,(offered(s,w,L,R,lin,low,best[0]),"two axes"))
                        if s!=n and best[0]<ppm:
                            best = max(best,(offered(n,w,L,R,price-hi,lo,best[0]),"whole"))
                    if best[0]<ppm:
                        raise ArithmeticError(("failed minimum",w,n,s,tile,lo,hi,best))
                    if w==2 and n>=6540 and best[0]<12800:
                        p = offered(s,w,L,R,f[s]-high,low,best[0],mixed=True)
                        if p<12800 and n!=s:
                            p = offered(n,w,L,R,price-hi,lo,p,mixed=True)
                        if p<12800:
                            p = offered(s,w,L,R,f[s]-high,low,p)
                        if p<12800 and n!=s:
                            p = offered(n,w,L,R,price-hi,lo,p)
                        if p<12800:
                            raise ArithmeticError(("failed scalar minimum",w,n,s,tile,p))
                    counts[best[1]] += 1
                rank_ties += len(seen)>1
            print("orders",256,SMALL,"width",w,"placement ties",ties,
                  "product ties",rank_ties,"placements",dict(counts),flush=True)
        if next(records_in,None) is not None:
            raise ArithmeticError("trailing data")


def large(book,tables,node):
    for w in (1,2):
        floor = rim_floor(tables,w,LAST)
        stream = grids(w,LAST)
        cur = next(stream)
        live = []
        # Include every possible core above SMALL, even if never optimal.
        first_core = SMALL*7//8+1
        bands = ((first_core,32768,4000),(32769,65536,4000),
                 (65537,98304,4000),(98305,131072,4000),(131073,LAST,10000))
        position = LAST
        for first,last,ppm in reversed(bands):
            worst = (SCALE,)
            counts = Counter()
            for s,end,val,ms in reverse_blocks(tables,w,first,last):
                if end!=position:
                    raise ArithmeticError("coverage")
                position = s-1
                low,high,g,leaves = conservative([node(m,0,s) for m in ms])
                add,groups = shifted(book,tables,ms[0],s) if len(ms)==1 else (0,[])
                g += add
                y = farthest(tables,w,LAST,floor,s,end,val)
                upper = public(tables,w,y)[0]
                L,R = upper-low,high+2*(upper-val)//3
                best = max((ratio(L,R,L-a+b,R-b),"leaf") for a,b,_ in trade(L+R,R,leaves,g))
                if groups:
                    best = max(best,max((ratio(L,R,a,b),"bundle")
                                        for a,b in bundles(L,R,g,groups)))
                # A padded grid remains admissible at every smaller core.
                while cur and cur[0]>=end:
                    _,a,b,_ = cur
                    if not any(u<=a and v<=b for u,v in live):
                        live = [(u,v) for u,v in live if u<a or v<b]
                        live.append((a,b))
                    cur = next(stream,None)
                for a,b in live:
                    best = max(best,(ratio(L,R,val-high-a,low-b),"grid"))
                if best[0]<ppm:
                    raise ArithmeticError(("failed band",w,s,end,ppm,best))
                counts[best[1]] += 1
                worst = min(worst,(best[0],s,end,y,best[1]))
            print("cores",first,last,"width",w,"worst ppm, core, ceiling, method",
                  worst,"intervals",dict(counts),flush=True)
        if position!=first_core-1:
            raise ArithmeticError("coverage")


def grid_powers(tables,node):
    """Supplement the nested examples with three explicit whole-order grids."""
    for w in (1,2):
        n_max = 131072
        f = array("Q",[0])
        f.extend(public(tables,w,i)[0] for i in range(1,n_max+1))
        floor = rim_floor(tables,w,n_max)
        def ranks(s):
            if not s:
                return 0,0
            _,ms = public(tables,w,s)
            return conservative([node(m,0,s) for m in ms])[:2]

        for n,recipe in ((131072,(4,13,0,15,48)),) if w==1 else (
                (65536,(4,8,2,8,48)),(131072,(4,14,1,6,48))):
            (side,a,b,_) = next(x for x in grids(w,n_max) if x[3]==recipe)
            if side<n:
                raise ArithmeticError("short power grid")
            price = min(border_ties(f,w,floor,n,f[n]))[0]
            bounds = []
            for c,s,tile,calls in border_ties(f,w,floor,n,price):
                if c!=price:
                    raise ArithmeticError("inconsistent minimum")
                x,y = ranks(s)
                u,v = ranks(tile)
                bounds.append((x+calls*u,y+calls*v))
            lo,hi = min(x for x,y in bounds),max(y for x,y in bounds)
            ppm = ratio(price-lo,hi,price-hi-a,lo-b)
            if ppm<10000:
                raise ArithmeticError(("power grid",n,w,ppm))
            print("grid",w,n,side,"total",price,"products",lo,hi,
                  "new",a,b,"min ppm",ppm,flush=True)


def price_from_wires(s,w,groups):
    """Independent expanded bill for the full exchange including all padding."""
    # Each branch contains singletons and paths. Recover the two base sizes
    # directly from the complete groups, without using the reference tables.
    shapes = {(outer,inner):(b,j,v) for _,_,_,_,(outer,inner,b,j,v) in groups}
    if len(shapes)!=4 or any(shapes[i,0]!=shapes[i,1] for i in (0,1)):
        raise ArithmeticError("incomplete example groups")
    b,i,x = shapes[0,0]
    other,j,y = shapes[1,0]
    t = x<<i
    def paths(d):
        return 3*((d//2)*(d//2-1)-1)
    rb,cb = MAPS[b]
    eb = paths(b)
    count, = [n for _,n,_,_,tag in groups if tag[:2]==(0,0)]
    a, = [d for d,(r,_) in MAPS.items() if (r-4*paths(d))*(rb-4*eb)==count]
    ra,ca = MAPS[a]
    ea = paths(a)
    v = ceil(s,a)
    if b!=other or t!=y<<j or v>b*t:
        raise ArithmeticError("missing common base")
    fa,ka,da = front(a//2)
    fb,kb,db = front(b//2)
    common = min(i,j)
    forward = w*fa*v*v
    forward += w*ka*(fb*t*t+3*common*(b*t)**2//4)
    forward += w*(ca-ra+a*a-fa+da)*kb*t*t
    products = 0
    for terms,copies,depth,leaf in ((ra-4*ea,ra-4*ea,i,x),(4*ea,3*ea,j,y)):
        forward += w*copies*3*(depth-common)*kb*t*t//4
        forward += w*copies*(cb-rb+b*b-fb+db)*t*t
        signed = copies*(rb-eb)
        forward += w*signed*3*(7**depth-4**depth)*leaf*leaf
        products += terms*rb*7**depth*leaf**3
        if w==2:
            forward += 3*signed*7**depth*leaf*leaf
    if w==2:
        products *= 3
        forward += 9*s*s
    return forward+products-w*(a*v)**2,products


def examples(book,tables,node,write):
    """Reconstruct whole-square examples at the same price as the best rim."""
    from pathlib import Path
    grid_powers(tables,node)
    orders = (12288,16384,24576,32768,49152,58848,65536)
    data = ["field\torder\tcontrol_linear\tcontrol_products\tmap_saving\texchange_saving"
            "\tlinear\tproducts\tmin_ppm\tgroup_prefix"]
    for w in (1,2):
        f = [0]+[public(tables,w,n)[0] for n in range(1,orders[-1]+1)]
        floor = rim_floor(tables,w,orders[-1])
        for n in orders:
            if list(border_ties(f,w,floor,n,f[n]))!=[(f[n],n,0,0)]:
                raise ArithmeticError("alternative border")
            _,(mode,) = public(tables,w,n)
            low,R,g,leaves = node(mode,0,n)
            if low!=R or R!=sum(m*4**k*v**3 for (v,k),m in leaves.items()):
                raise ArithmeticError("nonunique or incomplete product accounting")
            L = f[n]-R
            extra,groups = shifted(book,tables,mode,n)
            if price_from_wires(n,w,groups)!=(L-g-extra,R):
                raise ArithmeticError(("direct wire bill",w,n))
            best = max((min(x*R,y*L),x,y) for x,y in bundles(L,R,g+extra,groups))
            _,x,y = best
            # Check the group prefix against the individual leaves it covers.
            allowed = Counter()
            used = y
            linear = 0
            tag = []
            for _,count,h,z,(i,k,b,j,v) in sorted(groups):
                q = 1 if w==1 else 3
                allowed[v,i+k] += count*q*7**j
                take = min(count,used//z)
                if take:
                    tag.append(".".join(map(str,(i,k,b,j,v,take))))
                    used -= take*z
                    linear += take*h
            if allowed!=leaves or used or linear+x!=g+extra or min(x,y)<=0:
                raise ArithmeticError(("example reconstruction",w,n))
            if n in (32768,65536) and (w==1 or n==32768) and ratio(L,R,x,y)<10000:
                raise ArithmeticError("power guarantee")
            row = ("real" if w==1 else "complex",n,L,R,g,extra,L-x,R-y,ratio(L,R,x,y),
                   "/".join(tag))
            data.append("\t".join(map(str,row)))
    path = Path(__file__).with_name("retained-orders.tsv")
    output = ("\n".join(data)+"\n").encode()
    if write:
        path.write_bytes(output)
    if path.read_bytes()!=output:
        raise ArithmeticError("example table differs")
    print(len(data)-1,"whole-square examples checked")


def crosscheck(book,tables):
    """Direct enumeration of every option, without interval propagation."""
    if len(MENU)!=179 or any(not (r>4*u and a-z>0 and 0<=g<=a-z)
                             for d,r,a,u,z,g in MENU):
        raise ArithmeticError("step constants")
    for i,(_,r,a,e,q,z) in enumerate(PRIOR):
        _,rank,_,b,j = BASES[i]
        if r!=rank or q!=7**j or (b>=10 and j==0 and MAPS[b]!=(r,a-MENU[i][-1])):
            raise ArithmeticError(("step identity",i))
    for mode,t in enumerate(tables):
        w = 1+(mode!=0)
        for k,(price,codes) in t.items():
            alpha = 3**k
            for s in range(1,min(2048,len(price)-1)+1):
                offers = []
                if mode!=2:
                    r = w*w*s**3
                    offers.append((alpha*(2*r-w*s*s)+2*(4**k-alpha)*r,DIRECT))
                if mode:
                    offers.append((3*tables[0][k][0][s]+alpha*(6-mode)*s*s,SPLIT))
                if s>1:
                    x,y,h = ceil(s,3),ceil(s,2),ceil(s,6)
                    offers.append((15*(price[x]+4*price[h])+w*alpha*x*(22*y+36*x),RECT))
                    for i,(d,r,a,e,q,z) in enumerate(PRIOR):
                        v = ceil(s,d)
                        flag = 8<<(2*i)
                        offers.append((r*price[v]+a*w*alpha*v*v,flag))
                        if e:
                            p = (r-4*e*q)*price[v]+e*q*t[k+1][0][v]+(a-z)*w*alpha*v*v
                            offers.append((p,flag<<1))
                best = min(offers)[0]
                if best!=price[s] or sum(key for p,key in offers if p==best)!=book.keys[codes[s]]:
                    raise ArithmeticError(("mismatched price or tie",mode,k,s))


def main(part,write):
    limit = dict(small=SMALL,large=LAST,examples=131072)[part]
    book = CodeBook()
    tables = []
    for mode in range(3):
        tables.append(build(book,limit,mode,
                            tables[0] if mode else None))
    crosscheck(book,tables)
    node = records(book,tables)
    if part=="small":
        small(book,tables,node)
    elif part=="examples":
        examples(book,tables,node,write)
    else:
        large(book,tables,node)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part",choices=("small","large","examples"))
    parser.add_argument("--write-examples",action="store_true")
    args = parser.parse_args()
    main(args.part,args.write_examples)
