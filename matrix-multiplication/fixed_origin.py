"""Keep the original LITA rank under the block shear and the shared lift."""
from array import array
from fractions import Fraction
from math import comb
from random import Random

import corner_gauge
import path_shear
import preweighted_boundary
import shared_lift
import weighted_lita as base
import zero_section


def saving(n):
    """Reduction relative to the 179-step control at an untransported base."""
    if n not in base.LITA:
        raise ValueError("expected a pinned base")
    d = n//2
    return 6*d*d+86*d-32


def axis(n, slot, *, formal=False):
    if n not in base.LITA or slot not in (0,1,2):
        raise ValueError("expected a pinned base and slot")
    tape = zero_section.compact(n*n+int(formal))
    add, scale, total = tape.add, tape.scale, tape.total
    d, t = n//2, n//2-2
    I = range(d)

    def x(b,i,j):
        row,col = divmod(b,2)
        return (1-2*col)*((row*d+i)*n+col*d+j+1)

    rho = [x(0,i,i) for i in I]
    u = [x(1,i,i) for i in I]
    # Determine the origin using the exceptional path at zero.
    A01 = add(x(0,0,1),-rho[0])
    C01 = add(x(3,0,1),-x(3,1,1))
    B01 = add(x(1,0,1),-C01)
    c01 = add(x(2,0,1),-x(2,1,1))
    c10 = add(x(2,1,0),-x(2,0,0))
    numerator = total((B01,-A01,c01,c10))
    g = scale(tape.n if formal else numerator,Fraction(1,3))
    twice = scale(g,2)
    c0 = [add(x(2,i,i),g) for i in I]
    c1 = [add(x(3,i,i),-c0[i]) for i in I]
    s, U, V = map(total,(rho,c0,c1))
    r,q = (scale(z,Fraction(1,t)) for z in (s,add(U,V)))
    y, forms, pairs = {}, {}, {}
    for i in I:
        for j in I:
            if i==j:
                forms[i,i] = (0,u[i],0,u[i])
                continue
            if (i,j)==(0,1):
                A,B,C = A01,B01,C01
            else:
                A = add(x(0,i,j),-rho[i])
                C = add(x(3,i,j),-x(3,j,j))
                B = add(x(1,i,j),-C)
            c = y[2,i,j] = add(x(2,i,j),-c0[j])
            a = y[0,i,j] = add(A,-c)
            b = y[1,i,j] = add(B,-a)
            f = y[3,i,j] = add(C,-c)
            E = add(x(1,i,j),-A)
            forms[i,j] = (A,B,C,E)
            pairs.update({(a,c):A,(a,b):B,(c,f):C,(b,f):E})
    tape.close("ordinary inputs")

    weight = -t if slot==0 else 1
    sums = [(total(forms[j,i][0] for j in I if j!=i),
             total(forms[i,j][1] for j in I),
             total(forms[i,j][2] for j in I if j!=i),
             total(forms[j,i][3] for j in I)) for i in I]
    h = Fraction(weight,2*t)
    halves = [tuple(scale(z,h) for z in row) for row in sums]
    top, bottom = (scale(total(row[k] for row in halves),Fraction(1,weight))
                   for k in (1,2))
    twice_K = scale(add(top,bottom),Fraction(1,t))
    corner = add(twice_K,g)
    y[0,d,d], y[3,d,d] = add(corner,q), add(corner,r)
    y[2,d,d], y[1,d,d] = -total((q,r,g)), -g
    delta = scale(add(corner,-y[2,d,d]),Fraction(1,2))
    cache = {}
    for i,(A,B,C,E) in enumerate(halves):
        z = scale(rho[i],weight)
        m, v = scale(add(c0[i],delta),weight), scale(add(c1[i],-delta),weight)
        for k,x0 in enumerate((add(B,-z),add(B,z),C,C)):
            y[k,i,d] = x0
        for k,x0 in enumerate((add(A,m),add(E,v),add(A,-m),add(E,-v))):
            y[k,d,i] = x0
        if slot==0:
            for k in range(4):
                cache[k,i,d], cache[k,d,i] = y[k,i,d], y[k,d,i]
    tape.close("border")

    # Rows are shifted by +g, columns by -g. Ordinary rows then lose
    # 2g, so both ordinary sums can just skip their diagonal g.
    cols, rows, shifted = {}, {}, {}
    for b in (0,3):
        cache[b,d,d] = scale(y[b,d,d],-t)
        for i in I:
            shifted[b,i] = add(total(y[b,i,j] for j in I if j!=i),
                               scale(y[b,i,d],-t//weight))
            cols[b,i] = add(total(y[b,j,i] for j in I if j!=i),
                            scale(y[b,d,i],-t//weight))
    cols[0,d] = total((top,-s,cache[0,d,d],-g))
    cols[3,d] = total((bottom,cache[3,d,d],-g))
    rows[3,d] = total((scale(total(y[3,d,j] for j in I),Fraction(1,weight)),
                       cache[3,d,d],g))
    rows[0,d] = total((U,-V,scale(delta,4),twice,-rows[3,d]))
    tape.close("margins")

    outputs = array("i",base.triangles(d,slot,True,tape,y,cache))
    tape.close("triangles")
    outputs.extend(path_shear.ordinary(d,slot,shared_lift._Path(tape,pairs),
                                      g,y,shifted,cols,complete=formal,diagonal=u))
    tape.close("ordinary")
    outputs.extend(preweighted_boundary.closing(d,slot,tape,g,y,rows,cols,
                       shifted,twice,u,cache if slot==0 else None))
    if len(outputs)!=base.LITA[n][0]+6*formal or not all(outputs):
        raise ArithmeticError("rank")
    tape.outputs = outputs
    return tape


def transformed(v,n):
    d = n//2
    out = [0]*(n*n)
    for i in range(d):
        for j in range(d):
            p = i*n+j
            a,b,c,f = (p,p+d,p+n*d,p+n*d+d)
            out[a],out[c] = v[a]-v[c],v[c]
            out[b],out[f] = v[a]-v[c]+v[b]-v[f],v[c]+v[f]
    return out


def dense(n):
    rng = Random(107*n)
    a,b,z = ([rng.randrange(-7,8) for _ in range(n*n)] for _ in range(3))
    for slot,v in enumerate((a,b,z)):
        original = zero_section.compact(n*n)
        original.outputs = array("i",corner_gauge.axis(n,slot,original))
        old = original.apply(transformed(v,n))
        del original
        tape = axis(n,slot)
        new = tape.apply(v)
        if new!=old:
            bad = next(i for i,(x,y) in enumerate(zip(new,old,strict=True)) if x!=y)
            raise ArithmeticError(("signed factor",n,slot,bad,old[bad],new[bad]))
        if slot==0:
            left = new
        elif slot==1:
            right = new
        else:
            out = tape.transpose([x*y for x,y in zip(left,right,strict=True)])
            if out!=[sum(a[i*n+k]*b[k*n+j] for k in range(n))
                     for j in range(n) for i in range(n)]:
                raise ArithmeticError("transpose")


def reference(n,slot):
    """Restore all six terms with an independent last input equal to 3g."""
    def prepare(tape,n,slot):
        result = corner_gauge.margins(tape,n,slot)
        j = result[0][0]-tape.n-1
        if tape.gates[j][1:]!=(None,Fraction(1,3)):
            raise ArithmeticError("origin scale")
        tape.gates.x[j] = tape.n
        return result
    tape = zero_section.compact(n*n+1)
    tape.outputs = array("i",corner_gauge.axis(n,slot,tape,complete=True,prepare=prepare))
    return tape


def check(n):
    from path_prices import steps
    d = n//2
    inputs = [i*n+j+k for i in (0,d) for j in (0,d) for k in (0,1)]+[n*n]
    rows = list(shared_lift._rows(d))
    charges = 0
    for slot in range(3):
        old = reference(n,slot)
        before,p = zero_section.linear_forms(old,rows,inputs)
        del old
        new = axis(n,slot,formal=True)
        zero_section.check_paths(new.outputs,n,slot)
        after,q = zero_section.linear_forms(new,rows,inputs)
        del new
        for (i,_),l,r in zip(rows,before,after,strict=True):
            l,r = dict(l),dict(r)
            for j in range(2):
                a,b,c,f = (l.get(j+2*t,0) for t in range(4))
                want = a+b,b,-a-b+c+f,-b+f
                if any(q*v!=p*r.get(j+2*t,0) for t,v in enumerate(want)):
                    raise ArithmeticError(("physical input",n,slot,i,j))
            if q*l.get(8,0)!=p*r.get(8,0):
                raise ArithmeticError(("formal origin",n,slot,i))
        del before,after
        tape = axis(n,slot)
        # Path check after excising the two exceptional triples.
        a = 16*comb(d+1,3)
        for i in range(a+6,a+6+12*(d*(d-1)-1),12):
            for k in range(3):
                h = (k+1)%3
                e = (slot+k)%3
                x,y = (k,3+k,9+h,6+h)[e:e+2]
                if tape.outputs[i+x]!=(-1,1,-1)[e]*tape.outputs[i+y]:
                    raise ArithmeticError(("path",n,slot,i))
        if tape.totals!={
            "ordinary inputs": (8*d*d-3*d+3,4),
            "border": (4*d*d+4*d+5,7*d+4 if slot==0 else 4*d+2),
            "margins": (4*d*d-3*d+10,4 if slot==0 else 4*d+3),
            "triangles": (2*a,4*d*(d-1) if slot==0 else 0),
            "ordinary": (8*d*(d-1)-4,2*d*(d-1)),
            "boundary": (43*d+11,19*d+10 if slot==0 else 6*d+5),
            "center": ((19,12) if slot==0 else (20,9))}:
            raise ArithmeticError(("stage counts",n,slot,tape.totals))
        charges += len(tape.gates)
        del tape
    row, = (s for s in steps(closing=True,gauge=True) if s[0]==n and s[4]==1)
    _,rank,linear,paths,_,_ = row
    if (rank!=base.LITA[n][0] or paths!=3*(d*(d-1)-1)
            or linear-(charges+rank-n*n)!=saving(n)):
        raise ArithmeticError(("base bill",n))
    if n in (10,12,16,32):
        dense(n)
    print(n,"rank",rank,"saving",saving(n),"coefficients",3*len(inputs)*len(rows),flush=True)


if __name__=="__main__":
    import sys
    for n in (map(int,sys.argv[1:]) if sys.argv[1:] else base.LITA):
        check(n)
