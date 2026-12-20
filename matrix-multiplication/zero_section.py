"""Specialize the free common origin of the LITA lift to zero.

Use all ordinary paths, substitute zero for the four-gate origin and
fold only zero operands. See zero-section.md for the trilinear identity.
"""
from array import array
from fractions import Fraction
from math import comb
from random import Random

import closing_sums
import corner_gauge
import weighted_lita as base


class Gates:
    """Store signed references in packed arrays even for the largest base."""
    def __init__(self):
        self.x = array("i")
        self.y = array("i")
        self.c = array("i")
        self.codes = {None:0}
        self.values = [None]

    def __len__(self):
        return len(self.x)

    def append(self,gate):
        x,y,c = gate
        if c not in self.codes:
            self.codes[c] = len(self.values)
            self.values.append(c)
        self.x.append(x)
        self.y.append(y or 0)
        self.c.append(self.codes[c])

    def __getitem__(self,i):
        if isinstance(i,slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        return self.x[i], self.y[i] or None, self.values[self.c[i]]

    def __setitem__(self,i,gate):
        x,y,c = gate
        if c is not None or not y:
            raise ValueError("only addition reassociation is supported")
        self.x[i],self.y[i],self.c[i] = x,y,0

    def __delitem__(self,i):
        del self.x[i], self.y[i], self.c[i]

    def index(self,item,start):
        return next(i for i in range(start,len(self)) if self[i]==item)


def compact(inputs):
    t = base.Tape(inputs)
    t.gates = Gates()
    return t


def origin(n):
    d = n//2
    return n*n+8*d*d+2*d+4


def check_origin(n,number,gate):
    d,g = n//2,origin(n)
    source = ((1,-(d+2),None), (g-3,(d+1)*n+1,None),
              (g-2,-((d+1)*n+d+2),None), (g-1,None,Fraction(1,3)))
    if gate!=source[number-g+3]:
        raise ArithmeticError(("origin definition",n,number,gate))


def axis(n,slot,shorten=True):
    """Build one reduced circuit including its signed output incidence."""
    raw = compact(n*n)
    prepare = closing_sums.margins if shorten else corner_gauge.margins
    outputs = array('i',corner_gauge.axis(n,slot,raw,complete=True,prepare=prepare))
    g = origin(n)
    stage = {}
    end = n*n
    for name,(a,s) in raw.totals.items():
        end += a+s
        stage[end] = name
    tape = compact(n*n)
    live = array("i",range(n*n+1))

    def read(x):
        if g-3<=abs(x)<g:
            raise ArithmeticError("other use of deleted origin summand")
        return live[x] if x>0 else -live[-x]

    for i,(x,y,c) in enumerate(raw.gates,n*n+1):
        if g-3<=i<=g:
            check_origin(n,i,(x,y,c))
            val = 0
        elif y is None:
            a = read(x)
            val = tape.scale(a,c) if a else 0
        else:
            a,b = read(x),read(y)
            val = tape.add(a,b) if a and b else a or b
        live.append(val)
        if i in stage:
            tape.close(stage[i])
    tape.outputs = array('i',(read(j) for j in outputs))
    if not all(tape.outputs) or len(outputs)!=base.LITA[n][0]+6:
        raise ArithmeticError("invalid outputs")
    return tape

def dense(n):
    """Exact dense multiplication over the rationals."""
    rng = Random(103*n)
    x,y = ([rng.randrange(-5,6) for _ in range(n*n)] for _ in range(2))
    a = axis(n,0).apply(x)
    b = axis(n,1).apply(y)
    z = axis(n,2).transpose([u*v for u,v in zip(a,b,strict=True)])
    for j in range(n):
        for i in range(n):
            if z[n*j+i]!=sum(x[n*i+k]*y[n*k+j] for k in range(n)):
                raise ArithmeticError(("dense product",n,i,j,z[n*j+i]))


def saving(n):
    """Map saving at the untransported base, including transpose change."""
    d = n//2
    return 3*d*d+12*d+44


def check_paths(outputs,n,slot):
    """Verify actual wire identities, signs and coverage in this slot."""
    d = n//2
    start = 16*comb(d+1,3)
    for first in range(start,start+12*d*(d-1),12):
        used = set()
        for k in range(3):
            l = (k+1)%3
            seq = (k,3+k,9+l,6+l)
            used.update(seq)
            e = (slot+k)%3
            x,y = seq[e:e+2]
            if outputs[first+x]!=(-1,1,-1)[e]*outputs[first+y]:
                raise ArithmeticError(("path edge",n,slot,first,e))
        if used!=set(range(12)):
            raise ArithmeticError("overlapping paths")


def orbit_rows(d):
    """Rows seen on inputs supported on the first at most six labels."""
    from itertools import combinations
    m = min(d,6)
    start = 0
    for count,size in ((3,16),(2,24),(1,26),(0,10)):
        vertices = range(d+int(count==3))
        for labels in combinations(vertices,count):
            dummy = tuple(i for i in labels if m<=i<d)
            if dummy==tuple(range(m,m+len(dummy))):
                weight = comb(d-m,len(dummy))
                yield from ((start+j,weight) for j in range(size))
            start += size


def linear_forms(tape,rows,coordinates):
    """Propagate sparse rational forms. Clear one common denominator per slot."""
    from math import lcm
    size = tape.n+len(tape.gates)+1
    needed = bytearray(size)
    for i,_ in rows:
        needed[abs(tape.outputs[i])] = 1
    for j in range(size-1,tape.n,-1):
        if needed[j]:
            x,y,_ = tape.gates[j-tape.n-1]
            needed[abs(x)] = 1
            if y is not None:
                needed[abs(y)] = 1
    values = [None]*size
    empty = (1,{})
    for j in range(tape.n):
        values[j+1] = empty
    for i,x in enumerate(coordinates):
        values[x+1] = (1,{i:1})
    for j in range(tape.n+1,size):
        if not needed[j]:
            continue
        x,y,c = tape.gates[j-tape.n-1]
        u,a = values[abs(x)]
        if y is None:
            v = u*c.denominator
            k = c.numerator if x>0 else -c.numerator
            terms = {i:k*z for i,z in a.items()}
        else:
            v,b = values[abs(y)]
            den = lcm(u,v)
            k = (1 if x>0 else -1)*(den//u)
            terms = {i:k*z for i,z in a.items()}
            k = (1 if y>0 else -1)*(den//v)
            for i,z in b.items():
                h = terms.get(i,0)+k*z
                if h:
                    terms[i] = h
                else:
                    terms.pop(i,None)
            v = den
        values[j] = (v,terms) if terms else empty
    out = [tape.outputs[i] for i,_ in rows]
    denominator = lcm(*(values[abs(wire)][0] for wire in out))
    forms = []
    for wire in out:
        v,a = values[abs(wire)]
        k = (1 if wire>0 else -1)*(denominator//v)
        forms.append([(i,k*z) for i,z in a.items()])
    return forms,denominator


def check(n):
    """Exhaustive tensor coefficients by simultaneous ordinary-label symmetry."""
    from path_prices import steps
    d = n//2
    rows = list(orbit_rows(d))
    rank = base.LITA[n][0]+6
    if sum(m for _,m in rows)!=rank:
        raise ArithmeticError("orbit sizes")
    def support(p,q):
        return [i*n+j for i in range(n) for j in range(n) if i%d<p and j%d<q]
    X,Y,Z = support(1,2),support(4,4),support(6,6)
    denom = 1
    factors = []
    charge = rank-n*n
    for slot,domain in enumerate((X,Y,Z)):
        tape = axis(n,slot)
        check_paths(tape.outputs,n,slot)
        charge += len(tape.gates)
        forms,scale = linear_forms(tape,rows,domain)
        factors.append(forms)
        denom *= scale
        del tape
    a = next(a for side,r,a,_,q,_ in steps(closing=True,gauge=True)
             if side==n and q==1 and r==rank-6)
    if charge!=a-closing_sums.saving(n)-saving(n):
        raise ArithmeticError(("map charge",n,charge,a))
    # Pack the Z coefficients into a single integer. Even with signs,
    # reducing a zero sum modulo the radix successively forces every
    # coefficient to vanish because each has magnitude below the radix.
    size = rank
    for slot in factors:
        size *= max(abs(z) for form in slot for _,z in form)
    bits = (size+denom).bit_length()
    acc = [0]*(len(X)*len(Y))
    for (_,weight),left,right,test in zip(rows,*factors,strict=True):
        if not left or not right or not test:
            continue
        packed = sum(z << (bits*k) for k,z in test)
        for i,x in left:
            offset = i*len(Y)
            h = x*weight*packed
            for j,y in right:
                acc[offset+j] += h*y
    for i,x in enumerate(X):
        for j,y in enumerate(Y):
            if x%n==y//n:
                target = (y%n)*n+x//n
                acc[i*len(Y)+j] -= denom << (bits*Z.index(target))
    if any(acc):
        raise ArithmeticError(("nonzero coefficient of tensor difference",n))
    print(n, "rank", rank, "linear", charge, "checked coefficients", len(acc)*len(Z),flush=True)


if __name__=="__main__":
    for n in base.LITA:
        check(n)
        if n in (10,12,16,24,32):
            dense(n)
