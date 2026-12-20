"""Split only ordinary LITA paths, moving the extra change before expansion."""
from fractions import Fraction
from math import comb
from random import Random

import edge_shift
import pinned_boundary
from cropped_maps import advance, transforms
from pinned_prices import sheared
from practical_bases import LITA


def rows():
    for index,(b,r,a,e,q,z) in enumerate(sheared()):
        if b>=10 and q==1:
            pin = int(index<179)
            if pin:
                a -= pinned_boundary.saving(b)
            if r!=LITA[b][0]+6*(1-pin) or e!=3*((b//2)*(b//2-1)-pin):
                raise ArithmeticError("path counts")
            yield b,pin,r,a,e


def price(row,i,j,k,h=0):
    """Return side, (total, products) real, (total, products) complex."""
    b,pin,r,a,e = row
    d = b//2
    p = d*(d-1)
    if min(i,j,h)<0 or k<=0:
        raise ValueError("depth or length")
    s = (1<<j)*k
    v = s+h
    t = (1<<i)*v
    n = b*t
    # Ordinary terms, ordinary groups, and wires before X and Z.
    rho = 12*p-6*pin
    groups = rho-e
    wires = 7*p-pin+d
    front = (a-r+b*b)*t*t + 3*(i*n*n+j*(s<<i)**2*wires)//4
    inner = 3*((7**i-4**i)*v*v*(r-e)
               +groups*7**i*((7**j-4**j)*k*k+(3**j-2**j)*k*h))
    products = 7**i*(r*v**3-rho*(8**j-7**j)*k**3)
    real = front+inner+2*products-n*n
    conversion = min(4*(r-e)*t*t,3*(r-e)*t*t+9*n*n)
    complex_ = 2*front+3*inner+conversion+6*products-2*n*n
    return n,(real,products),(complex_,3*products)


def route(tape,b,pin,slot):
    """Factor the ordinary part as carried wires and two final sums per edge."""
    d = b//2
    p = d*(d-1)
    start = 16*comb(d+1,3)
    stop = start+12*p-6*pin
    ordinary = tape.outputs[start:stop]
    # X is component 2 in the second triple. Z is component 1 in the fourth.
    late = set()
    for a in range(start+6*pin,stop,12):
        for j in (3+(2-slot)%3,9+(1-slot)%3):
            w = tape.outputs[a+j]
            if w<=tape.n:
                raise ArithmeticError("expected a final forward sum")
            late.add(w)
    carried = set(map(abs,ordinary))-late
    diagonal = {i*b+d+i+1 for i in range(d)}
    if (len(late)!=2*(p-pin) or len(carried)!=7*p-pin or diagonal & carried):
        raise ArithmeticError("interface width")
    # A late gate has no other use. Reordering it cannot change a margin.
    if any(abs(x) in late or abs(y or 0) in late for x,y,_ in tape.gates):
        raise ArithmeticError("a delayed sum is live upstream")
    if any(abs(z) in late for i,z in enumerate(tape.outputs) if not start<=i<stop):
        raise ArithmeticError("a delayed sum feeds another component")
    for z in late:
        x,y,c = tape.gates[z-tape.n-1]
        if c is not None or abs(x) not in carried or abs(y) not in diagonal:
            raise ArithmeticError(("delayed operands",z,x,y))
    return start,stop,carried|diagonal,late


def check(row):
    b,pin,r,a,e = row
    gates = 0
    for slot in range(3):
        tape = (pinned_boundary if pin else edge_shift).axis(b,slot)
        start,stop,wires,late = route(tape,b,pin,slot)
        if len(tape.outputs)!=r or len(wires)+len(late)-b//2!=stop-start-e:
            raise ArithmeticError("signed groups")
        gates += len(tape.gates)
        del tape
    if gates+r-b*b!=a:
        raise ArithmeticError(("outer charge",row,gates))
    print(b,"pin",pin,"forward wires",len(wires),"delayed sums",len(late),flush=True)


def dense(row):
    """Order 40. First do one common bit, then one isolated or split bit."""
    from itertools import product

    b,pin,r,_,_ = row
    n = 4*b
    rng = Random(670+pin)
    raw = [[rng.randrange(-7,8) for _ in range(n*n)] for _ in range(3)]

    def forward(slot):
        tape = (pinned_boundary if pin else edge_shift).axis(b,slot)
        start,stop,wires,late = route(tape,b,pin,slot)
        ext,_ = transforms(slot)
        values = [None]
        for i,j in product(range(b),repeat=2):
            u,v = (j,i) if slot==2 else (i,j)
            cell = [raw[slot][(4*u+2*x+y)*n+4*v+2*z+w]
                    for x,z,y,w in product(range(2),repeat=4)]
            values.append(advance(cell,4,ext))

        def read(x):
            return values[x] if x>0 else [-a for a in values[-x]]

        def gate(g):
            x,y,c = g
            if y is None:
                return [a*Fraction(c) for a in read(x)]
            return [a+b for a,b in zip(read(x),read(y),strict=True)]

        for i,g in enumerate(tape.gates,tape.n+1):
            values.append(None if i in late else gate(g))
        ordinary = list(abs(x) for x in tape.outputs[start:stop])
        original = {}
        for w in set(ordinary):
            before = gate(tape.gates[w-tape.n-1]) if w in late else values[w]
            original[w] = advance(before,1,ext)
        for w in wires:
            values[w] = advance(values[w],1,ext)
        for w in late:
            values[w] = gate(tape.gates[w-tape.n-1])
        if any(values[w]!=z for w,z in original.items()):
            raise ArithmeticError("transport across final additions")
        return start,stop,[read(w) for w in tape.outputs]

    maps = [forward(s) for s in range(3)]
    start,stop = maps[0][:2]
    total = terms = 0
    for term in range(r):
        a,b0,c = (advance(u[2][term],4,transforms(s)[1]) for s,u in enumerate(maps))
        if start<=term<stop:
            x,y,z = (advance(u,1,transforms(s)[1]) for s,u in enumerate((a,b0,c)))
            total += sum(p*q*l for p,q,l in zip(x,y,z,strict=True))
            terms += 49
        else:
            for offset in range(0,28,4):
                for i,k,j in product(range(2),repeat=3):
                    total += a[offset+2*i+k]*b0[offset+2*k+j]*c[offset+2*i+j]
                    terms += 1
    a,b0,c = raw
    goal = sum(a[i*n+k]*b0[k*n+j]*c[i*n+j] for i,k,j in product(range(n),repeat=3))
    if total!=goal or terms!=price(row,1,1,1)[1][1]:
        raise ArithmeticError(("dense",pin,total,goal,terms))
    print("Checked exact trace at",n,"pin",pin,"terms",terms,flush=True)


if __name__=="__main__":
    import sys
    sides = set(map(int,sys.argv[1:])) or set(LITA)
    for row in rows():
        if row[0] in sides:
            check(row)
            if row[0]==10:
                dense(row)
