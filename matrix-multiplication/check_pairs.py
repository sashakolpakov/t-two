"""Check the new signed circuits and partial expansion one slot at a time."""
from fractions import Fraction
import sys

from select_pairs import maps, ordered


def routes(tape,n,pin,slot):
    """Each prefix may delay its final sums without affecting other gates."""
    from itertools import combinations
    from math import comb
    d = n//2
    tape_start = 16*comb(d+1,3)
    _,z = ordered(d,pin)
    starts = {ij:tape_start+24*i-6*pin for i,ij in enumerate(combinations(range(d),2))}
    seen,late,used = set(),set(),set()
    for count,(i,j) in enumerate(ordered(d,pin)[0],1):
        start = starts[i,j]
        selected = range(start,start+24)
        used.update(selected)
        groups = set(abs(tape.outputs[a]) for a in selected)
        final = {tape.outputs[a+k] for a in (start,start+12)
                 for k in (3+(2-slot)%3,9+(1-slot)%3)}
        if len(groups)!=18 or len(final)!=4 or groups & seen:
            raise ArithmeticError("path groups")
        carried = groups-final
        diagonal = {v*n+d+v+1 for v in (i,j)}
        for wire in final:
            if wire<=tape.n:
                raise ArithmeticError("expected an addition")
            a,b,c = tape.gates[wire-tape.n-1]
            if c is not None or abs(a) not in carried or abs(b) not in diagonal:
                raise ArithmeticError("wrong operands")
        for idx in paths(start):
            if len({abs(tape.outputs[a]) for a in idx})!=3:
                raise ArithmeticError("partial path groups")
        seen.update(groups|diagonal)
        late.update(final)
        if len(seen)-len(late)!=14*count+z[count]:
            raise ArithmeticError("carried width")
        yield selected,carried|diagonal,final
    if any(abs(a) in late or abs(b or 0) in late for a,b,_ in tape.gates):
        raise ArithmeticError("late sum used in another gate")
    if any(abs(x) in late and i not in used for i,x in enumerate(tape.outputs)):
        raise ArithmeticError("late sum used elsewhere")


def check_routes(row):
    import path_sums
    import zero_section
    from math import comb
    n,pin,r,a,e = row
    d = n//2
    p = d*(d-1)
    gates = 0
    for slot in range(3):
        tape = maps.axis(n,slot,pin)
        counts = {
            "ordinary inputs":(8*p+2*d-2+pin*(d+5),2+2*pin),
            "border":(4*d*d+d+3+pin,4*d+1 if slot else 3*d+3),
            "margins":(4*d*d-2*d+2+4*pin,4*d+2 if slot else 4),
            "triangles":(32*comb(d+1,3)-2*p,0 if slot else 4*p),
            "ordinary":(7*p-2*d+pin*(p-4),2*p),
            "boundary and center":(34*d+19+int(slot!=0)+pin*(2*d+11),
                                   6*d+12+pin if slot else 19*d+18+pin*(4-(d==5))),
        }
        if tape.totals!=counts:
            raise ArithmeticError(("stage counts",n,pin,slot,tape.totals,counts))
        if pin:
            path_sums.check_paths(tape,n,slot,False)
        else:
            zero_section.check_paths(tape.outputs,n,slot)
        for _ in routes(tape,n,pin,slot):
            pass
        gates += len(tape.gates)
        del tape
    if gates+r-n*n!=a:
        raise ArithmeticError(("map charge",n,pin,a,gates))
    print("base",n,"pin",pin,"rank",r,"linear",a,flush=True)


def paths(start):
    for offset in (start,start+12):
        for k in range(3):
            h = (k+1)%3
            yield tuple(offset+x for x in (k,3+k,9+h,6+h))


def dense(row,v):
    """One common bit and one selected bit on two pairs and two paths."""
    from itertools import product
    from random import Random
    from cropped_maps import advance, transforms

    b,pin,r,a,e = row
    n = 2*v*b
    rng = Random(768+v+pin)
    data = [[rng.randint(-4,4) for _ in range(n*n)] for _ in range(3)]

    def forward(slot):
        tape = maps.axis(b,slot,pin)
        selected,wires,late = set(),set(),set()
        for j,(idx,carry,final) in enumerate(routes(tape,b,pin,slot)):
            if j<2:
                selected.update(idx)
                wires.update(carry)
                late.update(final)
            if j==2:
                for group in list(paths(idx.start))[:2]:
                    selected.update(group)
                    wires.update(abs(tape.outputs[t]) for t in group)
        if len(selected)!=56 or len(wires)!=28+ordered(b//2,pin)[1][2]+6:
            raise ArithmeticError("partial selection")
        ext,inner = transforms(slot)
        size = v*v
        corner = [0,1,v,v+1]

        def extend(u):
            x = u.copy()
            for i in range(0,len(x),size):
                for j,z in zip(corner,ext(*(u[i+k] for k in corner)),strict=True):
                    x[i+j] = z
            return x

        def read(t,w):
            return t[w] if w>0 else [-x for x in t[-w]]

        def gate(t,w):
            x,y,c = tape.gates[w-tape.n-1]
            if y is None:
                return [Fraction(c)*a for a in read(t,x)]
            return [a+b for a,b in zip(read(t,x),read(t,y),strict=True)]

        raw = [None]
        for i,j in product(range(b),repeat=2):
            h,k = (j,i) if slot==2 else (i,j)
            xs = [data[slot][((2*h+l)*v+y)*n+(2*k+m)*v+z]
                  for l,m,y,z in product(range(2),range(2),range(v),range(v))]
            raw.append(advance(xs,size,ext))
        for w in range(tape.n+1,tape.n+len(tape.gates)+1):
            raw.append(gate(raw,w))
        changed = {w:extend(raw[w]) for w in wires}
        for w in late:
            changed[w] = gate(changed,w)
        result = []
        for i,w in enumerate(tape.outputs):
            x = read(raw,w)
            if i in selected:
                test = read(changed,w)
                if test!=extend(x):
                    raise ArithmeticError("incorrect routing")
                x = test
            result.append(advance(x,size,inner))
        return selected,result

    (sel,A),(idx,B),(key,Z) = map(forward,range(3))
    if sel!=idx or idx!=key:
        raise ArithmeticError("different terms chosen")
    count = actual = 0
    for term in range(r):
        for off in range(0,7*v*v,v*v):
            a0,b0,z0 = (x[term][off:off+v*v] for x in (A,B,Z))
            if term in sel:
                y = [transforms(s)[1](x[0],x[1],x[v],x[v+1])
                     for s,x in enumerate((a0,b0,z0))]
                actual += sum(p*q*t for p,q,t in zip(*y,strict=True))
                count += 7
                a0[v],a0[v+1] = a0[v+1],a0[v]
                b0[1],b0[v],b0[v+1] = b0[v+1],b0[1],b0[v]
            for i,k,j in product(range(v),repeat=3):
                p,q,t = a0[v*i+k],b0[v*k+j],z0[v*i+j]
                if term in sel:
                    if max(i,k,j)<2:
                        continue
                    # Each one-exterior face needs a distinct dual correction.
                    if j==2 and i==k==1:
                        q -= b0[2]
                    if i==2 and k==j==0:
                        t += z0[v*i+1]
                    if k==2 and i==0 and j==1:
                        p -= a0[v+k]
                actual += p*q*t
                count += 1
    x,y,z = data
    target = sum(x[i*n+k]*y[k*n+j]*z[i*n+j] for i,k,j in product(range(n),repeat=3))
    if actual!=target or count!=7*(r*v**3-56):
        raise ArithmeticError(("trace",actual,target,count))
    print("exact trace",n,"pin",pin,"products",count,flush=True)


if __name__=="__main__":
    sides = set(map(int,sys.argv[1:]))
    for row in maps.rows():
        n,pin = row[:2]
        if not sides or n in sides:
            check_routes(row)
            if n in (10,12,16):
                maps.dense(n,pin)
            if n==10:
                for v in (2,3):
                    dense(row,v)
