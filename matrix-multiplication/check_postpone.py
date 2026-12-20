"""Check the two independent delays in interleaved.postpone on narrow tapes.

Run python3 -B -S check_postpone.py [even sides]. Compare signed gate
operands exactly, treating the lifted coordinates as formal letters.
"""
from itertools import combinations, permutations
from math import comb

from shear_potential import axis


def require(ok, *detail):
    if not ok:
        raise ArithmeticError(detail)


def inspect(tape,n,slot,pin):
    d = n//2
    out = tape.outputs
    cut = tape.n + sum(sum(tape.totals[k]) for k in ("ordinary inputs","border","margins"))
    end = cut + sum(tape.totals["triangles"])
    last = end + sum(tape.totals["ordinary"])
    # 1 marks a deferred output and 2 its private first addition.
    drop = bytearray(tape.n+len(tape.gates)+1)

    def pair(w,lo,hi):
        require(lo<w<=hi,"addition outside stage",w)
        x,y,c = tape.gates[w-tape.n-1]
        require(y and c is None,"expected addition",w)
        return x,y

    def delay(w,kind=1):
        require(not drop[w],"shared deferred wire",w)
        drop[w] = kind

    def cycle(p):
        return tuple(out[p+(j-slot)%3] for j in range(3))

    # Decode the physical row order independently of the choice of slot.
    start = pos = 16*comb(d+1,3)
    forms,letters,paths = {},{},{}
    for edge in combinations(range(d),2):
        for i,j in permutations(edge):
            keep = not pin or (i,j)!=(0,1)
            negC,E,_ = cycle(pos)
            A,_,B = cycle(pos+(6 if keep else 3))
            C = -negC
            if keep:
                checkC,p,X = cycle(pos+3)
                negA,Z,q = cycle(pos+9)
                require((checkC,negA,q)==(C,-A,p),"path aliases",i,j)
                paths[i,j] = X,Z,p
            pos += 12 if keep else 6
            forms[i,j] = A,B,C,E
            a,c = pair(A,end,last)
            b,f = pair(E,end,last)
            require(pair(B,end,last)==(a,b) and pair(C,end,last)==(c,f),
                    "inconsistent edge letters",i,j)
            require(max(map(abs,(a,b,c,f)))<=cut,"late edge letter")
            letters[i,j] = a,b,c,f
    require(pos-start==12*d*(d-1)-6*pin,"ordinary row count")

    # Identify g physically and verify the omitted path as a linear identity.
    g = tape.n+9 if pin else 0
    if pin:
        terms = {}
        def collect(w,k):
            if w<0:
                w,k = -w,-k
            if w<=tape.n:
                terms[w] = terms.get(w,0)+k
                return
            a,b,c = tape.gates[w-tape.n-1]
            collect(a,k if b else k*c)
            if b:
                collect(b,k)
        for wire in (letters[0,1][1],letters[1,0][2],-g):
            collect(wire,1)
        del collect
        require(not any(terms.values()),"nonzero pinned path",terms)

    diag = [-(i*n+d+i+1) for i in range(d)]
    used = set()
    for (i,j),(X,Z,p) in paths.items():
        _,B,_,E = forms[j,i]
        for wire,h,u in ((X,E,diag[i]),(Z,B,diag[j])):
            require(pair(wire,end,last)==(h,u),"delayed path",i,j,wire)
            used.add(u)
            delay(wire)
        if pin:
            p,z = pair(p,end,last)
            require(z==-g,"pin sign",i,j)
        require(pair(p,end,last)==(letters[i,j][1],letters[j,i][2]),"path",i,j)
    require(used==set(diag),"diagonal width")
    x = drop.count(1)
    require(x==2*(d*(d-1)-pin),"X,Z count",x)

    pos = m = 0
    for vertices in combinations(range(d+1),3):
        if vertices[-1]==d:
            pos += 16
            continue
        # The first and last permutations carry the two pure orientations.
        first = pos
        for i,j,k in permutations(vertices):
            u,v,w = ((j,k,i),(i,j,k),(k,i,j))[slot]
            forward = i<j<k or j<k<i or k<i<j
            cycle_order = vertices if forward else vertices[::-1]
            for b in (0,3):
                sign = -1 if b==3 and slot==2 else 1
                pure = first+(0 if forward else 12)+(2 if b else 0)
                if (i,j,k)==cycle_order:
                    require(pos==pure,"pure position")
                    h,z = pair(sign*out[pos],cut,end)
                    require((*pair(h,cut,end),z)==(letters[i,j][b],letters[j,k][b],
                                                   letters[k,i][b]),"pure sign or cycle",pos)
                    pos += 1
                # In the test slot negate the entire Q difference again.
                # A_uv + B_vw - P, or E_uv + C_vw - Q, cancels the
                # pure letter on each of uv,vw and leaves its negative on wu.
                r,s = (3,2) if b else (0,1)
                left,right = forms[u,v][r],forms[v,w][s]
                y,z = (pair(t,end,last)[0 if b else 1] for t in (left,right))
                final = sign*out[pos]
                h,t = pair(final,cut,end)
                require((*pair(h,cut,end),t)==(y,z,-letters[w,u][b]),
                        "mixed sign or letters",pos,pure)
                delay(h,2)
                delay(final)
                m += 1
                pos += 1
        require(pos==first+16,"triangle row count")
    require(pos==start and m==2*d*(d-1)*(d-2),"mixed count",m)

    # Each private partial feeds only its final sum. Each final is used
    # once, directly by the output list. No other gate or output is lost.
    seen = bytearray(len(drop))
    for index,(a,b,_) in enumerate(tape.gates,tape.n+1):
        for wire in (abs(a),abs(b or 0)):
            if drop[wire]:
                require(drop[wire]==2 and drop[index]==1 and not seen[wire],
                        "deferred gate escapes",wire,index)
                seen[wire] = 1
    for w in map(abs,out):
        if drop[w]:
            require(drop[w]==1 and not seen[w],"deferred output alias",w)
            seen[w] = 1
    require(drop.count(1)==x+m and drop.count(2)==m and seen.count(1)==x+2*m,
            "deferred counts")
    return x,m


def check(n,pin=True):
    for slot in range(3):
        x,m = inspect(axis(n,slot,pin,narrow=True),n,slot,pin)
    print("base",n,"pinned" if pin else "free","all slots, per slot X/Z",x,
          "mixed",m,"deferred additions",x+2*m,flush=True)


if __name__=="__main__":
    import sys
    for side in list(map(int,sys.argv[1:])) or range(10,65,2):
        for pinned in (True,False):
            check(side,pinned)
