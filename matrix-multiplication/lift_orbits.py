"""Prove wider free-origin identities by simultaneous relabeling of the three slots.

Every comparison is exact. Chunk digits to bound live integer sizes.
A proposed term permutation is verified on every coefficient of each
factor before using it to reduce the triple tensor test to eight rows.
"""
from argparse import ArgumentParser
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations, permutations
from math import lcm
from pathlib import Path
import json

from shear_potential import axis


def rotation(t):
    i = t.index(min(t))
    return t[i:]+t[:i]


def labels(order):
    # Enumerate terms under a suggested raw-label action. The monotone
    # triangle sums see cyclic orientation only; open triples are ordered.
    d = len(order)
    p = (*order,d)
    for vertices in combinations(range(d+1),3):
        for i,j,k in permutations(vertices):
            t = (p[i],p[j],p[k])
            for z in (0,3):
                if i<j<k or i>j>k:
                    yield "circle",rotation(t),z
                yield "triple",t,z
    for edge in combinations(order,2):
        for i,j in permutations(edge):
            for a in range(12):
                yield "path",i,j,a
    for i in order:
        for a in range(26):
            yield "border",i,a
    for a in range(10):
        yield "center",a


def permutations_for(d):
    ordinary = list(range(d))
    keys = list(labels(ordinary))
    table = {key:i for i,key in enumerate(keys)}
    assert len(table)==len(keys)
    for image in (ordinary[1:]+[0],[1,0]+ordinary[2:]):
        terms = [table[key] for key in labels(image)]
        assert sorted(terms)==list(range(len(keys)))
        raw = image+[i+d for i in image]
        coords = [i*2*d+j for i in raw for j in raw]
        yield coords,terms


def chunks(size,bits,length=48):
    for start in range(0,size,length):
        stop = min(start+length,size)
        yield [0]*start+[1 << (bits*i) for i in range(stop-start)]+[0]*(size-stop)


def equivariance(d,program,group):
    den = lcm(*program.den)
    factors = [den//x for x in program.den]
    bits = (2*max(x*y for x,y in zip(factors,program.bound,strict=True))).bit_length()
    for data in chunks(4*d*d,bits):
        y = [a*b for a,b in zip(program.forward(data),factors,strict=True)]
        for coords,terms in group:
            x = [data[i] for i in coords]
            for j,z,f in zip(terms,program.forward(x),factors,strict=True):
                if z*f!=y[j]:
                    raise ArithmeticError(("action",d,j))
    return bits


def integer_maps(b):
    # The old verifier checks module-local size constants. Bind them
    # here in a separate instance while reusing the same integer compiler.
    d = b//2
    spec = spec_from_file_location("_proof",Path(__file__).with_name("check_lift_identity.py"))
    compiler = module_from_spec(spec)
    spec.loader.exec_module(compiler)
    compiler.N,compiler.SIZE = b,b*b
    compiler.RANK = (b**3+9*b**2+17*b+12)//3+6
    for slot in range(3):
        tape = axis(b,slot,pin=False,narrow=True)
        yield compiler.IntegerMap(tape),len(tape.gates)


def verify(b):
    if b%2 or b<10:
        raise ValueError(b)
    d,size = b//2,b*b
    group = list(permutations_for(d))
    maps,gates = zip(*integer_maps(b),strict=True)
    a,g,c = maps
    rank = len(a.den)
    assert all(len(terms)==rank for _,terms in group)
    widths = [equivariance(d,t,group) for t in maps]
    # The relabeling group is S_d. Representatives in the first slot
    # fix the two quadrant bits and whether the ordinary indices agree.
    units = [(r*d,col*d+off) for r in (0,1) for col in (0,1) for off in (0,1)]
    scale = [x*y*z for x,y,z in zip(a.den,g.den,c.den,strict=True)]
    common = lcm(*scale)
    weights = [common//x for x in scale]
    bound = sum(q*x*y*z for q,x,y,z in zip(weights,a.bound,g.bound,c.bound,strict=True))
    bits = (bound+common).bit_length()
    starts = []
    for i,h in units:
        x = [0]*size
        x[i*b+h] = 1
        starts.append(a.forward(x))
    for data in chunks(size,bits):
        right = [x*f for x,f in zip(g.forward(data),weights,strict=True)]
        for (i,h),left in zip(units,starts,strict=True):
            z = c.transpose(x*y for x,y in zip(left,right,strict=True))
            expected = [0]*size
            expected[i::b] = [common*v for v in data[b*h:b*h+b]]
            if z!=expected:
                raise ArithmeticError(("trace",b,i,h))
    return dict(order=b,terms=rank,rows=len(units),coefficients=b**6,
                action_bits=widths,trace_bits=bits,denominator=common,
                forward=list(gates),outer=sum(gates)+rank-size)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("orders",type=int,nargs="+")
    for b in parser.parse_args().orders:
        print(json.dumps(verify(b),sort_keys=True),flush=True)
