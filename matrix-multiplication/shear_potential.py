"""Rank-one similarity and a common potential on each of three LITA slots."""
from array import array
from fractions import Fraction
from random import Random

import fixed_origin
import path_shear
import preweighted_boundary
import shared_lift
import weighted_lita as base
import zero_section


class Fold(base.Tape):
    """Keep signed wire numbers and fold zero terms before emitting gates."""
    def __init__(self, n):
        super().__init__(n)
        self.gates = zero_section.Gates()

    def add(self, x, y):
        return super().add(x,y) if x and y else x or y

    def scale(self, x, c):
        return super().scale(x,c) if x else 0


def closing(tape,d,slot,g,y,rows,cols,shifted,twice,u,cache,aliases):
    # center_origin.center recognizes gates by shape, so record this small
    # suffix before replacing zero entries and previously available sums.
    at = tape.n+len(tape.gates)
    raw = base.Tape(at)
    out = list(preweighted_boundary.closing(d,slot,raw,g,y,rows,cols,shifted,
                                            twice,u,cache if slot==0 else None))
    live = []

    def read(w):
        if abs(w)<=at:
            return w
        v = live[abs(w)-at-1]
        return v if w>0 else -v

    for x,z,c in raw.gates:
        a = read(x)
        b = read(z) if z else z
        if (a,b,c) in aliases:
            v = aliases[a,b,c]
        else:
            v = tape.scale(a,c) if z is None else tape.add(a,b)
        live.append(v)
    tape.close("boundary and center")
    return [read(w) for w in out]


def axis(n,slot,pin=True,*,narrow=False):
    if n not in base.LITA or slot not in range(3):
        raise ValueError("base or slot")
    d = n//2
    t = d-2
    I = range(d)
    w = -t if slot==0 else 1
    tape = Fold(n*n)
    add,scale,total = tape.add,tape.scale,tape.total

    def x(b,i,j):
        r,c = divmod(b,2)
        return (1-2*c)*((r*d+i)*n+c*d+j+1)

    rho = [x(0,i,i) for i in I]
    u = [x(1,i,i) for i in I]
    W = [x(3,i,i) for i in I]
    g = 0
    aliases = {}
    if pin:
        A01 = add(x(0,0,1),-rho[0])
        C01 = add(x(3,0,1),-W[1])
        B01 = add(x(1,0,1),-C01)
        num = total((B01,-A01,add(x(2,0,1),-x(2,1,1)),add(x(2,1,0),-x(2,0,0))))
        g = scale(num,Fraction(1,3))
        aliases[g,None,-3] = -num
    twice = scale(g,2)
    c0 = [add(x(2,i,i),g) for i in I]
    s = total(rho)
    r,q = (scale(z,Fraction(1,t)) for z in (s,total(W)))
    y,forms,pairs = {},{},{}
    for i in I:
        for j in I:
            if i==j:
                forms[i,i] = (0,u[i],0,u[i])
                continue
            if pin and (i,j)==(0,1):
                A,B,C = A01,B01,C01
            else:
                A = add(x(0,i,j),-rho[i])
                C = add(x(3,i,j),-W[j])
                B = add(x(1,i,j),-C)
            c = y[2,i,j] = add(x(2,i,j),-c0[j])
            a = y[0,i,j] = add(A,-c)
            b = y[1,i,j] = add(B,-a)
            f = y[3,i,j] = add(C,-c)
            E = add(x(1,i,j),-A)
            forms[i,j] = A,B,C,E
            pairs.update({(a,c):A,(a,b):B,(c,f):C,(b,f):E})
    tape.close("ordinary inputs")

    def partial(i, terms):
        # Reuse two path outputs per label (the step-two cycle).
        k = (i+2)%d
        key = terms[k],terms[i]
        v = pairs[key] = add(*key)
        return total([v]+[terms[j] for j in I if j not in (i,k)])

    sums = [(total(forms[j,i][0] for j in I if j!=i),
             partial(i,[forms[i,j][1] for j in I]),
             total(forms[i,j][2] for j in I if j!=i),
             partial(i,[forms[j,i][3] for j in I])) for i in I]
    doubles = [tuple(scale(z,Fraction(w,t)) for z in row) for row in sums]
    top,bottom = (scale(total(row[k] for row in doubles),Fraction(1,w)) for k in (1,2))
    K4 = scale(add(top,bottom),Fraction(1,t))
    corner = add(K4,g)
    T = total((corner,q,r))
    y[0,d,d],y[3,d,d] = add(corner,q),add(corner,r)
    y[2,d,d],y[1,d,d] = -T,-g
    cache = {}
    for i,(A,B,C,E) in enumerate(doubles):
        h = scale(rho[i],w)
        m = add(c0[i],T)
        v = scale(add(W[i],-m),w)
        m = scale(m,w)
        for k,z in enumerate((-h,add(B,h),0,C)):
            y[k,i,d] = z
        for k,z in enumerate((add(A,m),add(E,v),-m,-v)):
            y[k,d,i] = z
        if slot==0:
            for k in range(4):
                cache[k,i,d],cache[k,d,i] = y[k,i,d],y[k,d,i]
        aliases[y[0,i,d],y[1,i,d],None] = B
        aliases[y[0,d,i],y[2,d,i],None] = A
        aliases[y[1,d,i],y[3,d,i],None] = E
    tape.close("border")

    cols,rows,shifted = {},{},{}
    for b in (0,3):
        cache[b,d,d] = scale(y[b,d,d],-t)
        for i in I:
            shifted[b,i] = add(total(y[b,i,j] for j in I if j!=i),
                               scale(y[b,i,d],-t//w))
            cols[b,i] = add(total(y[b,j,i] for j in I if j!=i),
                            scale(y[b,d,i],-t//w))
        rows[b,d] = total((scale(total(y[b,d,j] for j in I),Fraction(1,w)),
                           cache[b,d,d],g))
    cols[0,d] = total((-s,cache[0,d,d],-g))
    cols[3,d] = total((bottom,cache[3,d,d],-g))
    tape.close("margins")

    if narrow:
        # Recompute the local sums in the suffix so they need not cross
        # the tensor factor boundary in triangle_exchange.
        pairs.clear()
        aliases.clear()
    out = array("i",base.triangles(d,slot,True,tape,y,cache))
    tape.close("triangles")
    out.extend(path_shear.ordinary(d,slot,shared_lift._Path(tape,pairs),
               g,y,shifted,cols,complete=not pin,diagonal=u))
    tape.close("ordinary")
    out.extend(closing(tape,d,slot,g,y,rows,cols,shifted,twice,u,cache,aliases))
    if len(out)!=base.LITA[n][0]+6*(not pin) or not all(out):
        raise ArithmeticError("rank or zero factor")
    tape.outputs = out
    return tape


def transformed(v,n):
    """Explicit H M H^{-1}, H = [[I,0],[J/(2t),I]]."""
    d = n//2
    alpha = Fraction(1,2*(d-2))
    out = list(v)
    for j in range(n):
        z = alpha*sum(v[i*n+j] for i in range(d))
        for i in range(d,n):
            out[i*n+j] += z
    for i in range(n):
        z = alpha*sum(out[i*n+j] for j in range(d,n))
        for j in range(d):
            out[i*n+j] -= z
    return out


def dense(n,pin):
    rng = Random(973*n+pin)
    a,b,c = ([rng.randrange(-7,8) for _ in range(n*n)] for _ in range(3))
    for slot,v in enumerate((a,b,c)):
        data = transformed(v,n)
        old = fixed_origin.axis(n,slot,formal=not pin).apply(data if pin else data+[0])
        tape = axis(n,slot,pin)
        new = tape.apply(v)
        if new!=old:
            j = next(i for i,(x,y) in enumerate(zip(new,old,strict=True)) if x!=y)
            raise ArithmeticError(("factor",n,pin,slot,j,old[j],new[j]))
        if slot==0:
            left = new
        elif slot==1:
            right = new
        else:
            got = tape.transpose([x*y for x,y in zip(left,right,strict=True)])
            if got!=[sum(a[i*n+k]*b[k*n+j] for k in range(n))
                     for j in range(n) for i in range(n)]:
                raise ArithmeticError("transpose")


def saving(n,pin):
    """Reduction from the corresponding path_depth.rows() map."""
    d = n//2
    return 6*d*d+25*d+14-4*pin+pin*(d==5)


def rows():
    import path_depth
    for n,pin,r,a,e in path_depth.rows():
        yield n,pin,r,a-saving(n,pin),e
