"""A common block shear saves six d^2 linear operations at order 2d.

Compose all three trace slots with M -> H M H^{-1}, H = [[I,-I],[0,I]].
Build the entries and ordinary path sums directly from the physical
input. No explicit similarity or output conversion runs in the circuit.
"""
import argparse
from array import array
from random import Random

import orbit_share
import shared_lift
import zero_section
from weighted_lita import LITA


def saving(n):
    """Incremental reduction from orbit_share, summed over all three slots."""
    if n not in LITA:
        raise ValueError("expected an even pinned base")
    return 6*(n//2)**2


def _compose(source,n):
    d = n//2
    stage = "ordinary inputs"
    cut = sum(source.totals[stage])
    gates = source.gates
    tape = zero_section.compact(n*n)
    add = tape.add
    wires = array("i",[0])*(n*n+cut+1)

    def x(b,i,j):
        r,c = divmod(b,2)
        return (1-2*c)*((r*d+i)*n+c*d+j+1)

    def bind(old,new):
        wires[abs(old)] = new if old>0 else -new

    def read(old):
        if abs(old)>n*n+cut:
            return old-2*d*d if old>0 else old+2*d*d
        value = wires[abs(old)]
        if not value:
            raise ArithmeticError(("unexpected old dependency",old))
        return value if old>0 else -value

    pos = 0
    def expect(a,b):
        nonlocal pos
        if gates[pos]!=(a,b,None):
            raise ArithmeticError(("prefix mismatch",pos,gates[pos],a,b))
        pos += 1
        return n*n+pos

    # Old rho_i, c_i, e_i become x0_ii, x2_ii, x3_ii-x2_ii.
    for i in range(d):
        bind(expect(x(0,i,i),x(2,i,i)),x(0,i,i))
        bind(x(2,i,i),x(2,i,i))
        bind(x(3,i,i),add(x(3,i,i),-x(2,i,i)))

    # Reproduce the unchanged small sums and scales of the diagonal.
    while pos<cut-10*d*(d-1)-2*d:
        a,b,c = gates[pos]
        pos += 1
        bind(n*n+pos,add(read(a),read(b)) if b else tape.scale(read(a),c))

    for i in range(d):
        rho = n*n+i+1
        for j in range(d):
            if i==j:
                u = expect(expect(x(1,i,i),rho),x(3,i,i))
                bind(u,x(1,i,i))
                continue
            a = expect(expect(x(0,i,j),-rho),x(2,j,j))
            b = expect(expect(x(1,i,j),rho),x(3,j,j))
            c = expect(x(2,i,j),-x(2,j,j))
            f = expect(x(3,i,j),-x(3,j,j))
            A,B,C,E = expect(a,c),expect(a,b),expect(c,f),expect(b,f)

            bind(A,add(x(0,i,j),-x(0,i,i)))
            bind(c,add(x(2,i,j),-x(2,j,j)))
            bind(C,add(x(3,i,j),-x(3,j,j)))
            bind(B,add(x(1,i,j),-read(C)))
            bind(a,add(read(A),-read(c)))
            bind(b,add(read(B),-read(a)))
            bind(f,add(read(C),-read(c)))
            bind(E,add(read(b),read(f)))

    if pos!=cut or len(tape.gates)!=cut-2*d*d:
        raise ArithmeticError("prefix length")
    tape.close(stage)
    # The remaining gates keep their relative order. All references past
    # the replaced prefix move down by the same fixed amount.
    if (tape.totals[stage][1]!=source.totals[stage][1]
            or gates.values[:len(tape.gates.values)]!=tape.gates.values):
        raise ArithmeticError("scale count changed")
    for i in range(cut,len(gates)):
        gates.x[i] = read(gates.x[i])
        if gates.y[i]:
            gates.y[i] = read(gates.y[i])
    for key in ("x","y","c"):
        getattr(gates,key)[:cut] = getattr(tape.gates,key)
    source.totals[stage] = tape.totals[stage]
    for i,x0 in enumerate(source.outputs):
        source.outputs[i] = read(x0)
    return source


def axis(n,slot):
    return _compose(orbit_share.axis(n,slot),n)


def check(n):
    """Compare each coefficient orbit to the explicit similarity."""
    d = n//2
    inputs = [i*n+j+k for i in (0,d) for j in (0,d) for k in (0,1)]
    rows = list(shared_lift._rows(d))
    count = 0
    for slot in range(3):
        old = orbit_share.axis(n,slot)
        before = len(old.gates)
        a,h = zero_section.linear_forms(old,rows,inputs)
        new = _compose(old,n)
        del old
        zero_section.check_paths(new.outputs,n,slot)
        count += before-len(new.gates)
        b,k = zero_section.linear_forms(new,rows,inputs)
        del new
        for (i,_),left,right in zip(rows,a,b,strict=True):
            p,q = dict(left),dict(right)
            for j in (0,1):
                A,B,C,D = (p.get(j+2*u,0) for u in range(4))
                want = (A+B,B,-A-B+C+D,-B+D)
                if any(k*x!=h*q.get(j+2*u,0) for u,x in enumerate(want)):
                    raise ArithmeticError(("coefficient",n,slot,i,j))
    if count!=saving(n):
        raise ArithmeticError(("total cost",n,count))
    print(n,"saved",count,"checked",3*len(inputs)*len(rows),flush=True)


def dense(n):
    rng = Random(461+n)
    a,b = ([rng.randint(-7,7) for _ in range(n*n)] for _ in range(2))
    x,y = axis(n,0).apply(a),axis(n,1).apply(b)
    z = axis(n,2).transpose([u*v for u,v in zip(x,y,strict=True)])
    if z!=[sum(a[i*n+k]*b[k*n+j] for k in range(n)) for j in range(n) for i in range(n)]:
        raise ArithmeticError("changed multiplication")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bases",nargs="*",type=int)
    for size in parser.parse_args().bases or LITA:
        check(size)
        if size in (10,16,32):
            dense(size)
