"""Count live binary tensor terms and reuse equal signed linear forms.

See cropped-maps.md. Each finite abelian group action translates the last
incomplete layer. The same translation acts on both copies of its index.
"""
from functools import cache
from itertools import product
from typing import NamedTuple

from binary_orientation import RAW, directions


def advance(data, stride, f):
    """Apply f to fibres of length four and step stride."""
    out = []
    for a in range(0, len(data), 4*stride):
        rows = [f(*data[a+r:a+4*stride:stride]) for r in range(stride)]
        for y in zip(*rows, strict=True):
            out.extend(y)
    return out


def address(i, j, depth):
    v = 0
    for b in reversed(range(depth)):
        v = 4*v + 2*(i>>b&1) + (j>>b&1)
    return v


def transforms(slot):
    """Every new sum is also a result of its stage, including u."""
    def ext(a,b,c,d):
        if slot==0:
            return a,b,d,c+d
        if slot==1:
            return a,c,d,b-a
        return a,b,c,b+d

    def inner(a,b,c,s):
        if slot==0:
            u = s-a
            return a,b,b-u,c,s,u,c-u
        if slot==1:
            u = c-s
            return a,b,c,u-b,s,u,u-a
        u = s+c
        return a+u,a,b,-c,s,u,u-b
    return ext,inner


class Slot(NamedTuple):
    mask: int
    real: int
    external: int
    boundary: int
    internal: int
    targets: int


@cache
def slot_cost(depth, slot, cut_i, cut_j):
    """Distinct wires. A signed coefficient vector uses balanced base four."""
    data = [0]*4**depth
    for i,j in product(cut_i, cut_j):
        k = address(i,j,depth)
        data[k] = 1<<(2*k)
    raw = len(cut_i)*len(cut_j)
    seen = set(data)
    seen.add(0)
    ext,inner = transforms(slot)
    strides = [4**k for k in reversed(range(depth))]
    for stride in strides:
        data = advance(data,stride,ext)
        seen.update(map(abs,data))
    external = len(seen)-1-raw
    boundary = set(map(abs,data))
    boundary.add(0)
    # Retain only the old forms outside the interface for the real saving.
    old = seen-boundary
    del seen
    initial = len(boundary)
    for stride in strides:
        data = advance(data,stride,inner)
        boundary.update(map(abs,data))
    internal = len(boundary)-initial
    real = external+internal-len(old & boundary)
    # Pack the Boolean support in term order, least significant bit first.
    active = 0
    for i in range(0,len(data),128):
        active |= sum(bool(v)<<j for j,v in enumerate(data[i:i+128]))<<i
    del old,boundary
    return Slot(active,real,external,initial-1,internal,len(set(map(abs,data))|{0})-1)


def layers(n, j, shift):
    m = 2**j
    k,v = divmod(n,m)
    out = [(tuple(range(m)),k)] if k else []
    if v:
        out.append((tuple(sorted(r^shift for r in range(v))),1))
    return out


class Charges(NamedTuple):
    real: int
    external: int
    width: int
    early: int
    internal: int
    late: int
    encoded: int
    rank: int


def charges(n, j, shift):
    """Dimensions, map charges and surviving product count for one tail."""
    if not 1<=j<=5 or n<1 or any(not 0<=r<2**j for r in shift):
        raise ValueError((n,j,shift))
    p,q,t = [layers(n,j,a) for a in shift]
    products = real = ext = width = early = inner = late = encoded = 0
    for slot, axes in enumerate(((p,q),(q,t),(p,t))):
        size = 0
        for (x,u),(y,v) in product(*axes):
            c = slot_cost(j,slot,x,y)
            real += u*v*c.real
            ext += u*v*c.external
            size += u*v*c.boundary
            inner += u*v*c.internal
            late += u*v*(1+(slot==2))*c.targets
            encoded += u*v*c.targets
        early += (1+(slot==2))*size
        width = max(width,size)
    for (x,u),(y,v),(z,w) in product(p,q,t):
        active = (slot_cost(j,0,x,y).mask & slot_cost(j,1,y,z).mask
                  & slot_cost(j,2,x,z).mask)
        products += active.bit_count()*u*v*w
    return Charges(real,ext,width,early,inner,late,encoded,products)


def bills(n,j,shift=(0,0,0)):
    """Real bill, Cartesian bill and number of surviving binary products."""
    c = charges(n,j,shift)
    cart = 2*c.external+c.early+3*c.internal
    return 2*c.rank+c.real-n*n,6*c.rank+cart-2*n*n,c.rank


def shifts(j):
    last = 2**j-1
    if j<=3:
        labels = range(last+1)
    elif j==4:
        labels = [0,last,5,10]
    else:
        labels = [0]
    return product(labels,repeat=3)


def lifted_price(row, t, c):
    """Move the outer step between the two cropped binary stages."""
    d,r,a,e,q,z = row
    if q!=1 or z!=e or d<10:
        raise ValueError("expected a single LITA base")
    n = d*t
    m = r-e
    front = d*d*c.external + (a-r+d*d)*c.width
    inner = m*c.internal
    products = r*c.rank
    real = front+inner+2*products-n*n
    conversions = (inner+m*c.early, m*c.late, m*c.encoded+9*n*n)
    rule = min(range(3),key=conversions.__getitem__)
    cart = 2*(front+inner)+conversions[rule]+6*products-2*n*n
    return real,cart,products,rule


def prepare(menu, limit, extra):
    """Screen translation choices before the large recursion tables exist."""
    rows = [(i,row) for i,row in enumerate(menu) if row[0]>=10 and row[4]==1]
    if len(rows)!=56:
        raise ArithmeticError("expected the pinned and free LITA rows")
    best = {}
    def put(n,w,price,products,tag):
        entry = price,tag,products
        if (n,w) not in best or entry<best[n,w]:
            best[n,w] = entry
    for t in range(2,extra+1):
        for j in range(1,6):
            if t<=2**j or t%(2**j)==0:
                continue
            distinct = {}
            for shift in shifts(j):
                c = charges(t,j,shift)
                distinct.setdefault(c,shift)
            for c,(x,y,z) in distinct.items():
                tag = f"shift/{j}/{x}/{y}/{z}"
                put(t,1,2*c.rank+c.real-t*t,c.rank,tag)
                put(t,2,6*c.rank+2*c.external+c.early+3*c.internal-2*t*t,3*c.rank,tag)
            # Keep only the undominated shapes for outer bases. The real
            # single-layer cost is irrelevant after the stages are separated.
            frontier = []
            for c in sorted(distinct,key=lambda v:(v.rank,v.internal,v.width)):
                if any(all(a<=b for a,b in zip(u[1:],c[1:])) for u in frontier):
                    continue
                frontier.append(c)
                x,y,z = distinct[c]
                for i,row in rows:
                    n = t*row[0]
                    if n>limit:
                        continue
                    a,b,r,mode = lifted_price(row,t,c)
                    tag = f"lift/{i}/{j}/{x}/{y}/{z}"
                    put(n,1,a,r,tag)
                    put(n,2,b,3*r,tag+f"/{mode}")
    slot_cost.cache_clear()
    return best


def dense(n,j,shifts):
    """Check an integer trace contraction through the actual cropped maps."""
    m = 2**j
    sets = []
    for s in shifts:
        positions = []
        for labels,count in layers(n,j,s):
            positions.extend([labels]*count)
        sets.append(positions)
    strides = [4**k for k in reversed(range(j))]

    def data(slot,i,k):
        return ((i*i+3*k-4*i*k+slot+1)%11-5,
                (i*(slot+1)+k*k+2*i*k-2)%13-6)

    def transform(slot,u,v):
        x,y = ((0,1),(1,2),(0,2))[slot]
        a,b = sets[x][u],sets[y][v]
        f,g = transforms(slot)
        p,q = [0]*(m*m),[0]*(m*m)
        for i,h in product(range(len(a)),range(len(b))):
            loc = address(a[i],b[h],j)
            p[loc],q[loc] = data(slot,u*m+i,v*m+h)
        for stride in strides:
            p,q = advance(p,stride,f),advance(q,stride,f)
        if slot==2:
            axes = [[x-y for x,y in zip(p,q,strict=True)],
                    [-x-y for x,y in zip(p,q,strict=True)],q]
        else:
            axes = [p,q,[x+y for x,y in zip(p,q,strict=True)]]
        bitset = slot_cost(j,slot,a,b).mask
        for idx,row in enumerate(axes):
            for stride in strides:
                row = advance(row,stride,g)
            axes[idx] = row
        return axes,bitset

    total = count = 0
    for i,k,h in product(*(range(len(a)) for a in sets)):
        a,u = transform(0,i,k)
        b,v = transform(1,k,h)
        c,w = transform(2,i,h)
        on = u&v&w
        count += on.bit_count()
        for r,s,t in zip(a,b,c,strict=True):
            # Use only the certified support, including the test slot.
            for off in range(0,len(r),128):
                bits = (on>>off)&((1<<128)-1)
                while bits:
                    bit = bits & -bits
                    pos = off+bit.bit_length()-1
                    total += r[pos]*s[pos]*t[pos]
                    bits -= bit
        del a,b,c
    goal = 0
    for i,k,h in product(range(n),repeat=3):
        a,b = data(0,i,k)
        c,d = data(1,k,h)
        x,y = data(2,i,h)
        goal += x*(a*c-b*d)+y*(a*d+b*c)
    if total!=goal or count!=bills(n,j,shifts)[2]:
        raise ArithmeticError(("dense contraction",n,j,total,goal,count))


def check_lift():
    """Direct trace check with a size-ten outer map and incomplete side three."""
    from fractions import Fraction
    import orbit_share
    import zero_section
    from practical_orders import revised

    d, t = 10, 3
    n = t*d
    shifts = (0,1,1)
    row, = [s for s in revised()[179:] if s[0]==d]
    _,r,linear,paths,_,_ = row
    tail = charges(t,1,shifts)
    matrices = [[(13*i*i+17*i+3*i*slot+slot)%29-14 for i in range(n*n)]
                for slot in range(3)]
    groups = []
    prices = []
    # The test has LITA indices in trace order and binary indices in
    # output order. Compute the external wires before the signed base.
    for slot, (u,v) in enumerate(((0,1),(1,2),(0,2))):
        tape = orbit_share.axis(d,slot)
        zero_section.check_paths(tape.outputs,d,slot)
        prices.append(len(tape.gates))
        f,g = transforms(slot)
        wires = {}
        for x,y in product(range(2),repeat=2):
            xlabels = layers(t,1,shifts[u])[x][0]
            ylabels = layers(t,1,shifts[v])[y][0]
            for i,h in product(range(d),repeat=2):
                a = [0]*4
                p,q = (h,i) if slot==2 else (i,h)
                for s,l in enumerate(xlabels):
                    for z,k in enumerate(ylabels):
                        a[2*l+k] = matrices[slot][(t*p+2*x+s)*n+t*q+2*y+z]
                for j,w in enumerate(f(*a)):
                    wires.setdefault((x,y,j),[]).append(Fraction(w))
        # This test evaluates even duplicate columns. Check that the
        # repeated parent outputs cost at most the claimed group count.
        columns = {k:tape.apply(a) for k,a in wires.items()}
        if len(set(map(abs,tape.outputs)))>r-paths:
            raise ArithmeticError("too many parent groups")
        result = {}
        for x,y in product(range(2),repeat=2):
            selected = {}
            values = []
            for i,key in enumerate(tape.outputs):
                zz = tuple(columns[x,y,j][i] for j in range(4))
                unit = tuple(a if key>0 else -a for a in zz)
                if abs(key) not in selected:
                    selected[abs(key)] = g(*unit)
                z = selected[abs(key)]
                values.append(z if key>0 else tuple(-a for a in z))
            result[x,y] = values
        groups.append(result)
    if sum(prices)!=linear-r+d*d:
        raise ArithmeticError(("outer maps",prices,row))
    total = 0
    count = 0
    for i,k,h in product(range(2),repeat=3):
        mask = 127
        for slot,(x,y) in enumerate(((0,1),(1,2),(0,2))):
            a,b = (layers(t,1,shifts[z])[(i,k,h)[z]][0] for z in (x,y))
            mask &= slot_cost(1,slot,a,b).mask
        for a,b,c in zip(groups[0][i,k],groups[1][k,h],groups[2][i,h],strict=True):
            for j in range(7):
                if mask>>j&1:
                    total += a[j]*b[j]*c[j]
                    count += 1
    a,b,c = matrices
    expected = sum(a[i*n+k]*b[k*n+h]*c[i*n+h] for i,k,h in product(range(n),repeat=3))
    if total!=expected or count!=lifted_price(row,t,tail)[2]:
        raise ArithmeticError(("composed trace",total,expected,count))
    print("Exact order-30 trace and",count,"products checked")


def check():
    check_lift()
    from binary_fringe import crop
    for slot in range(3):
        f,g = transforms(slot)
        signs = tuple(zip(*(g(*f(*z)) for z in RAW),strict=True))
        if signs!=directions(slot,0):
            raise ArithmeticError(("binary factors",slot))
    for j in range(1,6):
        m = 2**j
        for n in (m,2*m+1,3*m-1):
            a,b,r = bills(n,j)
            old = crop(n,j,1)
            z = (n+m-1)//m
            maps = (3*j*4**(j-1)+3*(7**j-4**j))*z*z
            if old!=2*r+maps-n*n or a>old or b>crop(n,j,2):
                raise ArithmeticError(("unshifted bound",n,j))
            if n==m and (a!=old or b!=crop(n,j,2)):
                raise ArithmeticError("full layer")
        dense(m+max(1,m//2-1),j,(m-1,m//2,0))
        slot_cost.cache_clear()
        print("Binary depth",j,"checked",flush=True)


if __name__=="__main__":
    check()
