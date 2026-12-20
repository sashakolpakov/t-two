"""Execute the two-prefix order-100 product over F_65521.

Use the order-10 LITA tensor twice. Split each signed forward circuit at
the actual live wires, apply both prefixes first, then both suffixes.
The test slot runs the adjoints in reverse stage order. This dense fixture
checks one complete product and counts all scalar arithmetic in the circuit.
Run python3 -B -S double_product.py. No external data files are needed.
"""
from array import array
from random import Random

import corner_gauge
import path_product
import path_shear
import preweighted_boundary
import weighted_lita as base


P = 65521
N, D = 10, 5
SIDE, WIDTH, SHARED, RANK = 100, 154, 637, 694


def axis(slot):
    """Mark the cut on the original wires, before merging path pairs."""
    tape = base.Tape(SIDE)
    (g,y,rows,cols,cache,shifted), twice, _, _ = corner_gauge.margins(tape,N,slot)
    start = len(tape.gates)
    early = set(range(tape.n+1,tape.n+start+1))
    outputs = list(base.triangles(D,slot,True,tape,y,cache))
    tape.close("triangles")
    at = len(outputs)
    border = {}
    if slot == 0:
        border = preweighted_boundary.cached_edges(tape,D,y,cache,start)
        early.update(border.values())
    first = tape.n+len(tape.gates)+1
    outputs.extend(path_shear.ordinary(D,slot,tape,g,y,shifted,cols))
    tape.close("ordinary")
    end = len(outputs)
    u = range(first,first+D)
    early.update(u)
    outputs.extend(preweighted_boundary.closing(
        D,slot,tape,g,y,rows,cols,shifted,twice,u,border))
    tape.outputs = outputs
    cut = {border.get(key,v) for key,v in y.items()
           if key[1] != key[2] or (key[1] == key[2] == D and key[0] != 1)}
    cut.update((g,twice,*u,*shifted.values(),rows[0,D],rows[3,D],*cols.values()))
    check = base.Tape(SIDE)
    if (outputs != list(corner_gauge.axis(N,slot,check)) or tape.gates != check.gates
            or len(cut) != WIDTH or not cut <= early):
        raise ArithmeticError(("changed order-ten axis",slot))
    return (tape,at,end), (early,sorted(cut))


def split(original, early, cut):
    """Renumber two linear tapes, keeping signs on reads and outputs."""
    first, second = base.Tape(SIDE), base.Tape(WIDTH)
    left = {i:i for i in range(1,SIDE+1)}
    right = {old:i for i,old in enumerate(cut,1)}

    def read(index, wire):
        return index[wire] if wire > 0 else -index[-wire]

    for k,(x,y,c) in enumerate(original.gates,original.n+1):
        tape, index = (first,left) if k in early else (second,right)
        a = read(index,x)
        index[k] = tape.scale(a,c) if y is None else tape.add(a,read(index,y))
    first.outputs = [left[v] for v in cut]
    second.outputs = [read(right,v) for v in original.outputs]
    if (len(second.outputs) != SHARED or
            len(first.gates)+len(second.gates) != len(original.gates)):
        raise ArithmeticError("incorrect cut size")
    return first,second


def adjoint(tape):
    """Reverse the signed edges, omitting the first addition into each wire."""
    out = base.Tape(len(tape.outputs))
    values = [None]*(tape.n+1+len(tape.gates))

    def push(wire, value):
        if wire < 0:
            wire,value = -wire,-value
        prior = values[wire]
        values[wire] = value if prior is None else out.add(prior,value)

    for i,wire in enumerate(tape.outputs,1):
        push(wire,i)
    for k in reversed(range(len(tape.gates))):
        x,y,c = tape.gates[k]
        v = values[tape.n+1+k]
        if v is None:
            raise ArithmeticError("unused gate")
        if y is None:
            push(x,out.scale(v,c))
        else:
            push(x,v)
            push(y,v)
    out.outputs = values[1:tape.n+1]
    if None in out.outputs or len(out.gates) != len(tape.gates)+out.n-tape.n:
        raise ArithmeticError("transpose charge")
    return out


def rows(data, tape):
    """Apply a linear map to each row, returning the transposed array."""
    m,rem = divmod(len(data),tape.n)
    if rem:
        raise ArithmeticError("incomplete row")
    result = array("I",[0])*(m*len(tape.outputs))
    gates = [(x,y,None if y else c.numerator*pow(c.denominator,-1,P) % P)
             for x,y,c in tape.gates]
    for i in range(m):
        v = [0,*data[i*tape.n:(i+1)*tape.n]]
        for x,y,c in gates:
            a = v[x] if x > 0 else -v[-x]
            if y is None:
                v.append(a*c % P)
            else:
                v.append((a+(v[y] if y > 0 else -v[-y])) % P)
        for j,k in enumerate(tape.outputs):
            result[j*m+i] = v[k] if k > 0 else -v[-k] % P
    return result, m*len(gates)


def both_axes(data, maps):
    # Two transpositions per stage restore the outer/inner axis order.
    work = 0
    for tape in maps:
        for _ in range(2):
            data,charge = rows(data,tape)
            work += charge
    return data,work


def multiply(a,b,refs):
    """All ordered pairs of rank terms, including every signed test merge."""
    result = array("I",[P])*(SHARED**2)  # P marks an empty accumulator
    terms = list(zip(*refs,strict=True))
    products = merges = 0
    for (i,x),(j,y),(k,z) in terms:
        sign = x*y*z
        for (u,s),(v,t),(w,r) in terms:
            value = a[i*SHARED+u]*b[j*SHARED+v]
            products += 1
            if sign*s*t*r < 0:
                value = -value
            pos = k*SHARED+w
            if result[pos] != P:
                value += result[pos]
                merges += 1
            result[pos] = value % P
    if P in result or products != RANK**2 or merges != RANK**2-SHARED**2:
        raise ArithmeticError("incorrect term coverage")
    return result,products,merges


def check():
    axes,cuts = zip(*(axis(s) for s in range(3)),strict=True)
    tapes,refs = path_product.share(axes)
    maps = [split(t,*cut) for t,cut in zip(tapes,cuts,strict=True)]
    charges = [(len(p.gates),len(b.gates)) for p,b in maps]
    if charges != [(573,1358),(552,1206),(552,1206)]:
        raise ArithmeticError(("linear counts",charges))

    rng = Random(637694)
    x,y = (array("I",(rng.randrange(1,P) for _ in range(SIDE**2))) for _ in range(2))
    # Each 100 x 100 index is written as a pair of base-ten indices.
    locations = [(i*N+k)*SIDE+j*N+l for i in range(N) for j in range(N)
                 for k in range(N) for l in range(N)]
    a,left = both_axes(array("I",(x[i] for i in locations)),maps[0])
    b,right = both_axes(array("I",(y[i] for i in locations)),maps[1])
    merged,products,merges = multiply(a,b,refs)
    del a,b
    data,test = both_axes(merged,[adjoint(t) for t in reversed(maps[2])])
    # Both test slots use the tr(ABC) convention, so C[j,i] reads (AB)[i,j].
    for i in range(SIDE):
        for j in range(SIDE):
            expected = sum(x[i*SIDE+k]*y[k*SIDE+j] for k in range(SIDE)) % P
            pos = (j//N*N+i//N)*SIDE+(j%N)*N+i%N
            if data[pos] != expected:
                raise ArithmeticError(("different entry",i,j,data[pos],expected))

    forward = [l*(SIDE+WIDTH)+s*(WIDTH+SHARED) for l,s in charges]
    total = left+right+test+products+merges
    if ([left,right,test] != [*forward[:2],forward[2]+SHARED**2-SIDE**2]
            or total != 4361300):
        raise ArithmeticError(("order-100 charge",left,right,test,total))
    print("Verified all",SIDE**2,"entries modulo",P)
    print("Input maps",left,right,"test transpose",test,
          "products",products,"merges",merges,"total",total)


if __name__ == "__main__":
    check()
