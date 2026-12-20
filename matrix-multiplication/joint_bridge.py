"""Check linear savings in every optimal control core including tied choices."""
from array import array
from joint_bound import steps
from path_prices import tables
from joint_grid import N
from section_total import ceil

MENU = tuple(steps())
CAP = (1<<64)-1


def square_block(low,high,w,price,gain,child,alpha):
    """Square-step prices are constant up to each multiple of the step side."""
    size = high-low+1
    costs = array("Q",[CAP])*size
    saved = array("Q",[CAP])*size
    for d,r,a,u,z,g in MENU:
        for v in range(ceil(low,d),ceil(high,d)+1):
            end = min(d*v,high)-low
            area = w*v*v
            sub = price[v]
            c = r*sub+a*area*alpha
            f = r*gain[v]+g*area
            if u:
                deep,more = child
                delta = u*(deep[v]-4*sub)-z*area*alpha
                if delta<=0:
                    alt = (r-4*u)*gain[v]+3*u*more[v]+g*area
                    f = alt if delta<0 else min(f,alt)
                    c += delta
            if c<costs[end] or (c==costs[end] and f<saved[end]):
                costs[end],saved[end] = c,f
    best = least = CAP
    for j in range(size-1,-1,-1):
        c,g = costs[j],saved[j]
        if c<best or (c==best and g<least):
            best,least = c,g
        costs[j],saved[j] = best,least
    return costs,saved


def build(n,mode,real=None,k=0):
    """Payment at depth k, plus guaranteed unweighted map saving in one copy."""
    w = 1 if mode==0 else 2
    alpha = 3**k
    beta = 2*(4**k-alpha)
    price = array("Q",[0])*(n+1)
    gain = array("Q",[0])*(n+1)
    levels = build(ceil(n,10),mode,real,k+1) if n>1 else {}
    child = levels.get(k+1)
    low = 1
    while low<=n:
        high = min(n,low+8191,2*low-2) if low>1 else 1
        if low>1:
            # Both the square maps and their rebates are linear gates.
            costs,saved = square_block(low,high,w,price,gain,child,alpha)
        for s in range(low,high+1):
            c = (alpha*w*(2*w*s-1)+beta*w*w*s)*s*s
            g = 0
            if mode:
                a,b = real[k]
                offer = 3*a[s]+alpha*(4 if mode==2 else 5)*s*s
                if mode==2 or offer<c:
                    c,g = offer,3*b[s]
            if s>1:
                x,y,h = ceil(s,3),ceil(s,2),ceil(s,6)
                offer = 15*price[x]+60*price[h]+alpha*w*x*(22*y+36*x)
                if offer<=c:
                    a = 15*gain[x]+60*gain[h]+w*x*(2*y-x)
                    if offer<c or a<g:
                        c,g = offer,a
                offer = costs[s-low]
                if offer<c or (offer==c and saved[s-low]<g):
                    c,g = offer,saved[s-low]
            if c<price[s-1]:
                raise ArithmeticError(("monotonicity",s,k))
            price[s] = c
            gain[s] = g
        low = high+1
    levels[k] = price,gain
    return levels

def cubes(mode,tab,real):
    w = 1 if mode==0 else 2
    price,shared = tab[0][0],tab[1][0]
    count = [0]
    for s in range(1,3073):
        target = price[s]
        items = []
        if mode!=2 and w*(2*w*s-1)*s*s==target:
            items.append(w*w*(s//4)**3)
        if mode and 3*real[0][0][s]+(4 if mode==2 else 5)*s*s==target:
            items.append(3*real["counts"][s])
        if s>1:
            x,y,h = ceil(s,3),ceil(s,2),ceil(s,6)
            if 15*price[x]+60*price[h]+w*x*(22*y+36*x)==target:
                items.append(15*count[x]+60*count[h])
            for d,r,a,u,z,g in MENU:
                v = ceil(s,d)
                c = r*price[v]+a*w*v*v
                if c==target:
                    items.append(r*count[v])
                if u and c+u*(shared[v]-4*price[v])-z*w*v*v==target:
                    items.append((r-4*u)*count[v])
        count.append(min(items))
        if s>=4 and not (mode and s in (113,114)):
            if (144*count[s])**2<w*w*s**5:
                raise ArithmeticError(("cube capacity",s,mode,items))
    if mode:
        # Even on the last side in a plateau these child sizes cannot win.
        for v in (113,114):
            for d,r,a,u,z,_ in MENU:
                if d*v>3072:
                    c = r*price[v]+a*w*v*v+min(0,u*(shared[v]-4*price[v])-z*w*v*v)
                    if c<=price[d*v]:
                        raise ArithmeticError(("exceptional child",d,v))
    tab["counts"] = count


def compare_prefix():
    """Compare the accelerated tables with the original loop at all path depths."""
    opts = dict(gauge=True,closing=True)
    n = 7168
    old = tables(n,**opts)
    first = build(n,0)
    for mode in range(3):
        a = old if not mode else tables(n,old,mode==2,**opts)
        b = first if not mode else build(n,mode,first)
        for k,tab in enumerate(a):
            if b[k][0]!=tab.value:
                raise ArithmeticError(("accelerated recurrence",mode,k))


def check():
    if not (N==500000 and len(MENU)==179):
        raise ArithmeticError("finite range or square list")
    for d,r,a,u,z,g in MENU:
        if d>1024 or (r-4*u)**2<d**5 or min(a-r,a-z-r+u)<0:
            raise ArithmeticError(("propagation",d,r))
    compare_prefix()
    real = build(N,0)
    for mode in range(3):
        w = 1+(mode!=0)
        record = real if not mode else build(N,mode,real)
        cubes(mode,record,real)
        price,gain = record[0]
        lowest,least = None,None
        for s in range(225,N+1):
            top = min(N,8*s//7)
            upper = price[top]+(9*top*top if mode==2 else 0)
            # 8*ceil(R/80000) products, at most five extra linear gates each.
            if (gain[s]-40)*30000<11*upper:
                raise ArithmeticError(("linear budget",mode,s,gain[s],upper))
            if (120000*w)**2*s**5<(144*upper)**2:
                raise ArithmeticError(("cube budget",mode,s,upper))
            if lowest is None or gain[s]*lowest[1]<lowest[0]*upper:
                lowest = gain[s],upper,s
            if least is None or s**5*least[1]**2<least[0]**5*upper**2:
                least = s,upper
        print("mode",mode,"lowest saving / price bound",*lowest,
              "tightest capacity at",least[0],flush=True)
        del record,price,gain


if __name__=="__main__":
    check()
