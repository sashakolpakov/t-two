"""Reuse the same affine shift in two closing triples of the shared lift."""
import argparse
from fractions import Fraction
from random import Random

import shared_lift
import zero_section
from weighted_lita import LITA


def saving(n):
    """Incremental reduction over shared_lift, across the three maps."""
    if n not in LITA:
        raise ValueError("expected an even pinned base")
    return 5*(n//2)+3


def axis(n,slot):
    """Replace only the closing suffix, preserving all signed factors."""
    tape = shared_lift.axis(n,slot)
    d = n//2
    sums,scales = tape.totals.pop("boundary and center")
    size = sums+scales
    suffix = tape.gates[-size:]
    del tape.gates[-size:]
    tape.scales -= scales
    start = tape.n+len(tape.gates)
    tail = tape.outputs[-26*d-10:]
    rules = {}
    extra = start+size

    def gate(i):
        if not start<i<=start+size:
            raise ArithmeticError(("expected a closing wire",i))
        return suffix[i-start-1]

    def extend(g):
        nonlocal extra
        extra += 1
        rules[extra] = g
        return extra

    for i in range(d):
        def term(group,component):
            return tail[26*i+3*group+(component-slot)%3]

        # ((T + carried u) + cp) - a is the last form of triple five.
        T = term(4,2)
        for _ in range(3):
            T = gate(T)[0]
        targets = term(6,1),term(7,2)
        inputs = term(1,1),term(2,2)
        if slot==0:
            for target,x in zip(targets,inputs,strict=True):
                rules[target] = T,extend((x,None,-2)),None
            # The second triple starts with (r0+2ap)-L0.
            twice_ap = gate(gate(term(1,0))[0])[1]
            rules[term(6,2)] = term(0,1),-twice_ap,None
        else:
            half = extend((T,None,Fraction(1,2)))
            for target,x in zip(targets,inputs,strict=True):
                rules[target] = x,-half,None

    wires = {}
    def visit(i):
        if i<0:
            return -visit(-i)
        if i<=start:
            return i
        if i not in wires:
            x,y,c = rules[i] if i in rules else gate(i)
            wires[i] = tape.scale(visit(x),c) if y is None else tape.add(visit(x),visit(y))
        return wires[i]

    for k,x in enumerate(tail):
        tape.outputs[k-len(tail)] = visit(x)
    tape.close("boundary and center")
    if start+size-tape.n-len(tape.gates)!=(3*d+1 if slot==0 else d+1):
        raise ArithmeticError(("unexpected saving",n,slot))
    return tape


def check(n):
    """Check changed suffix on input orbits, plus a dense product at small bases."""
    d = n//2
    inputs = [i*n+j+k for i in (0,d) for j in (0,d) for k in (0,1)]
    start = LITA[n][0]+6-26*d-10
    rows = [(start+i,1) for i in range(3*26)]
    rows.extend((start+26*d+i,1) for i in range(10))
    count = 0
    for slot in range(3):
        original, new = shared_lift.axis(n,slot), axis(n,slot)
        count += len(original.gates)-len(new.gates)
        zero_section.check_paths(new.outputs,n,slot)
        if original.outputs[:start]!=new.outputs[:start]:
            raise ArithmeticError("changed earlier factors")
        a, h = zero_section.linear_forms(original,rows,inputs)
        b, k = zero_section.linear_forms(new,rows,inputs)
        for x,y in zip(a,b,strict=True):
            if {j:k*v for j,v in x}!={j:h*v for j,v in y}:
                raise ArithmeticError(("changed factor",n,slot))
        del original,new
    if count!=saving(n):
        raise ArithmeticError(("total cost",n,count))
    if n in (10,16,32):
        rng = Random(531+n)
        a,b = ([rng.randint(-7,7) for _ in range(n*n)] for _ in range(2))
        x,y = axis(n,0).apply(a),axis(n,1).apply(b)
        z = axis(n,2).transpose([u*v for u,v in zip(x,y,strict=True)])
        if z!=[sum(a[i*n+k]*b[k*n+j] for k in range(n)) for j in range(n) for i in range(n)]:
            raise ArithmeticError("changed multiplication")
    print(n,"saved",count,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bases",nargs="*",type=int)
    for size in parser.parse_args().bases or LITA:
        check(size)
