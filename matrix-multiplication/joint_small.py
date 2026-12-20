"""Verify joint percentages at small orders for all equal-price minimizers."""
from joint_bridge import MENU,build
from section_total import ceil


LIMIT = 230


def small(mode,record,transfer=None):
    """Minimum map saving among all minimizing roots, ignoring deeper savings."""
    price,shared = record[0][0],record[1][0]
    w = 1+(mode!=0)
    converted = [False]
    a = [0]
    b = [0]
    for s in range(1,LIMIT+1):
        best = price[s]
        opts = []
        if mode!=2 and w*(2*w*s-1)*s*s==best:
            opts.append((0,0))
        only_split = bool(mode) and not opts
        if mode:
            amount = 4 if mode==2 else 5
            if 3*transfer[0][s]+amount*s*s==best:
                opts.append((transfer[amount][s],0))
        if s>1:
            x,y,h = ceil(s,3),ceil(s,2),ceil(s,6)
            if 15*price[x]+60*price[h]+w*x*(22*y+36*x)==best:
                only_split = False
                opts.append((w*x*(2*y-x),0))
            for d,r,linear,u,z,g in MENU:
                v = ceil(s,d)
                c = r*price[v]+w*linear*v*v
                if c==best or (u and c+u*(shared[v]-4*price[v])-z*w*v*v==best):
                    j = d.bit_length()-1
                    bit = j if d==2**j and r==7**j else 0
                    if bit and (u or linear!=4*(7**j-4**j)+3*j*4**j//4):
                        raise ArithmeticError(("binary identification",d,r))
                    only_split = False
                    saved = w*g*v*v
                    if bit and mode==1 and converted[v]:
                        saved = max(saved,(7**j-4**j)*v*v)
                    opts.append((saved,bit))
        converted.append(only_split)

        def move(amount,g,j):
            if not j:
                return 3*g
            h = (2**j*ceil(s,2**j))**2
            return max(3*g,3*j*h//4-amount*(h-s*s))

        if mode:
            a.append(min(g for g,j in opts))
        else:
            a.append(min(move(4,g,j) for g,j in opts))
            b.append(min(move(5,g,j) for g,j in opts))
    if mode:
        return [0]+[max(g,h) for g,h in zip(a[1:],record[0][1][1:])]
    return {0:price,4:a,5:b}


def placements(n,w,price):
    yield price[n],n,0
    for s in range(n-n//8,n):
        for b in range(1,n+1):
            x,y,z = ceil(n,b),ceil(s,b),ceil(n-s,b)
            calls = z*(x*x+x*y+y*y)
            merges = calls-x*x-z*(x+y)
            total = price[s]+calls*price[b]+w*(n*n+b*b*merges)
            yield total,s,b


def records():
    real=build(LIMIT,0)
    cart=build(LIMIT,1,real)
    enc=build(LIMIT,2,real)
    transfer=small(0,real)
    gains={1:small(1,cart,transfer),2:small(2,enc,transfer)}
    for w in (1,2):
        if w==1:
            price,gain=real[0]
        else:
            opts=[[(cart[0][0][s],gains[1][s]),(enc[0][0][s]+9*s*s,gains[2][s])]
                  for s in range(LIMIT+1)]
            price,gain=zip(*(min(row) for row in opts))
        for n in range(2,LIMIT+1):
            plans=tuple(placements(n,w,price))
            c = min(plans)[0]
            ties = [(gain[s],s,b) for t,s,b in plans if t==c]
            yield w,n,c,ties


def check():
    lowest = {}
    exceptions = {1:[],2:[]}
    for w,n,c,ties in records():
        # cost saved in linear work per product removed is at least -11.
        denom = 10000 if w==2 or n>=228 else 100000
        g,s,b = min(ties)
        if (g-11)*3*denom<23*c:
            exceptions[w].append(n)
            continue
        for _,side,_ in ties:
            if side<2 or denom*w*side*side<6*c:
                raise ArithmeticError(("small cubes",w,n,side))
        key = w,denom
        if key not in lowest or (g-11)*lowest[key][1]<(lowest[key][0]-11)*c:
            lowest[key] = g,c,n,s,b
    if exceptions!={1:[*range(2,40),44,45,46,47,52,53,54,60,61,62,68,69,70],
                    2:[*range(2,14),15,17,19]}:
        raise ArithmeticError(("uncovered by these changes",exceptions))
    for key,values in sorted(lowest.items()):
        print("width and denominator",*key,"tightest saving, cost, order, core, tile",*values)


if __name__=="__main__":
    check()
