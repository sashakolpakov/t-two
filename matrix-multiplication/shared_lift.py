"""Recover four border aggregates from the ordinary zero-section paths.

The interface axis(n,slot) returns a zero_section-compatible signed tape.
All ordered pairs are present. The rank and each individual factor are
unchanged. No numerical approximation or coefficient search is used.
"""
from array import array
import argparse
from fractions import Fraction
from itertools import combinations
from random import Random

import path_shear
import preweighted_boundary
import weighted_lita as base
import zero_section


def saving(n):
    """Total reduction over zero_section, before any transport."""
    if n not in base.LITA:
        raise ValueError("expected an even pinned base")
    return 78*(n//2)+10


class _Path:
    """Substitute the precomputed pairs and fold zero in the path program."""
    total = base.Tape.total

    def __init__(self, tape, pairs):
        self.add_gate, self.scale, self.pairs = tape.add, tape.scale, pairs

    def add(self, x, y):
        if not x or not y:
            return x or y
        if (x, y) in self.pairs:
            return self.pairs[x, y]
        return self.add_gate(x, y)


def _prefix(n, slot, tape):
    d, t = n//2, n//2-2
    add, scale, total = tape.add, tape.scale, tape.total
    I = range(d)

    def raw(b, i, j):
        p, q = divmod(b, 2)
        return (1-2*q)*((p*d+i)*n+q*d+j+1)

    rho = [add(raw(0,i,i),raw(2,i,i)) for i in I]
    c0, c1 = ([raw(b,i,i) for i in I] for b in (2,3))
    s, U, V = map(total,(rho,c0,c1))
    r, q = (scale(v,Fraction(1,t)) for v in (s,add(U,V)))
    y, forms, pairs = {}, {}, {}
    for i in I:
        for j in I:
            a = y[0,i,j] = 0 if i==j else total((raw(0,i,j),-rho[i],c0[j]))
            b = y[1,i,j] = total((raw(1,i,j),rho[i],c1[j]))
            c = y[2,i,j] = 0 if i==j else add(raw(2,i,j),-c0[j])
            f = y[3,i,j] = 0 if i==j else add(raw(3,i,j),-c1[j])
            if i==j:
                forms[i,j] = (0,b,0,b)
            else:
                keys = ((a,c),(a,b),(c,f),(b,f))
                forms[i,j] = tuple(add(x,z) for x,z in keys)
                pairs.update(zip(keys,forms[i,j],strict=True))
    tape.close("ordinary inputs")

    # The ordered path sums A, B, C, E include diagonal 0, u, 0, u.
    # Slot zero needs only the already weighted border entries.
    weight = -t if slot==0 else 1
    sums = [(total(forms[j,i][0] for j in I if j!=i),
             total(forms[i,j][1] for j in I),
             total(forms[i,j][2] for j in I if j!=i),
             total(forms[j,i][3] for j in I)) for i in I]
    h = Fraction(weight,2*t)
    halves = [tuple(scale(x,h) for x in row) for row in sums]
    top, bottom = (scale(total(row[k] for row in halves),Fraction(1,weight))
                   for k in (1,2))
    twice_K = scale(add(top,bottom),Fraction(1,t))
    y[0,d,d], y[3,d,d] = add(twice_K,q), add(twice_K,r)
    y[2,d,d], y[1,d,d] = -add(q,r), 0
    delta = scale(add(twice_K,-y[2,d,d]), Fraction(1,2))
    cache, border_sums = {}, {}
    for i, (A,B,C,E) in enumerate(halves):
        u = scale(rho[i],weight)
        m, v = scale(add(c0[i],delta),weight), scale(add(c1[i],-delta),weight)
        for k, x in enumerate((add(B,-u),add(B,u),C,C)):
            y[k,i,d] = x
        for k, x in enumerate((add(A,m),add(E,v),add(A,-m),add(E,-v))):
            y[k,d,i] = x
        if slot==0:
            for k in range(4):
                cache[k,i,d], cache[k,d,i] = y[k,i,d], y[k,d,i]
            # Twice a weighted half is minus the corresponding path sum.
            for (x,z), w in zip(((y[0,d,i],y[2,d,i]),(y[0,i,d],y[1,i,d]),
                                 (C,C),(y[1,d,i],y[3,d,i])), sums[i], strict=True):
                border_sums[x,z] = -w
    tape.close("border")

    cols, rows, shifted = {}, {}, {}
    for b in (0,3):
        cache[b,d,d] = scale(y[b,d,d],-t)
        for i in I:
            shifted[b,i] = add(total(y[b,i,j] for j in I if j!=i),
                               scale(y[b,i,d],-t//weight))
            cols[b,i] = add(total(y[b,j,i] for j in I if j!=i),
                            scale(y[b,d,i],-t//weight))
    cols[0,d] = total((top,-s,cache[0,d,d]))
    cols[3,d] = add(bottom,cache[3,d,d])
    rows[3,d] = add(scale(total(y[3,d,j] for j in I),Fraction(1,weight)),cache[3,d,d])
    rows[0,d] = total((U,-V,scale(delta,4),-rows[3,d]))
    tape.close("margins")
    return y, rows, cols, shifted, cache, pairs, border_sums


def _closing(tape,d,slot,y,rows,cols,shifted,cache,border_sums):
    # Record this small suffix separately since center_origin.center reads
    # gate addresses in its raw input. Reuse the weighted sums and 2f=c+f.
    start = tape.n+len(tape.gates)
    raw = base.Tape(start)
    u = [y[1,i,i] for i in range(d)]
    outputs = list(preweighted_boundary.closing(d,slot,raw,0,y,rows,cols,shifted,
                                               0,u,cache if slot==0 else None))
    reduced, doubles = [], {}
    f = {y[3,i,d] for i in range(d)}

    def read(wire):
        if abs(wire)<=start:
            return wire
        target = reduced[abs(wire)-start-1]
        return target if wire>0 else -target

    for x,y2,c in raw.gates:
        a = read(x)
        if y2 is None:
            if c==-2 and a in f:
                w = -doubles[a]
            else:
                w = tape.scale(a,c) if a else 0
        else:
            b = read(y2)
            if (a,b) in border_sums:
                w = border_sums[a,b]
            else:
                w = tape.add(a,b) if a and b else a or b
            if a==b and a in f:
                doubles[a] = w
        reduced.append(w)
    tape.close("boundary and center")
    return [read(wire) for wire in outputs]


def axis(n,slot):
    """Build one map with unchanged signed rank-one outputs."""
    if n not in base.LITA or slot not in (0,1,2):
        raise ValueError("expected a pinned even order and a slot in 0,1,2")
    d = n//2
    tape = zero_section.compact(n*n)
    y, rows, cols, shifted, cache, pairs, border_sums = _prefix(n,slot,tape)
    outputs = array('i',base.triangles(d,slot,True,tape,y,cache))
    tape.close("triangles")
    outputs.extend(path_shear.ordinary(d,slot,_Path(tape,pairs),0,y,shifted,cols,
                                      complete=True))
    tape.close("ordinary")
    outputs.extend(_closing(tape,d,slot,y,rows,cols,shifted,cache,border_sums))
    if len(outputs)!=base.LITA[n][0]+6 or not all(outputs):
        raise ArithmeticError("invalid factor list")
    tape.outputs = outputs
    return tape


def _rows(d):
    """Representatives under permutations fixing ordinary labels 0 and 1."""
    start = 0
    for count,size in ((3,16),(2,24),(1,26),(0,10)):
        for labels in combinations(range(d+int(count==3)),count):
            free = tuple(i for i in labels if 2<=i<d)
            if free==tuple(range(2,2+len(free))):
                yield from ((start+k,1) for k in range(size))
            start += size
    if start!=base.LITA[2*d][0]+6:
        raise ArithmeticError("output partition")


def check(n):
    """Check factor equality over the rationals, and the actual gate count."""
    d = n//2
    inputs = [i*n+j+k for i in (0,d) for j in (0,d) for k in (0,1)]
    rows = list(_rows(d))
    total = 0
    for slot in range(3):
        old, new = zero_section.axis(n,slot), axis(n,slot)
        zero_section.check_paths(new.outputs,n,slot)
        saved = len(old.gates)-len(new.gates)
        scales = old.scales-new.scales
        if (saved,scales)!=((32*d+2,9*d-1) if slot==0 else (23*d+4,4*d+2)):
            raise ArithmeticError(("cost",n,slot,saved,scales))
        total += saved
        a, h = zero_section.linear_forms(old,rows,inputs)
        b, k = zero_section.linear_forms(new,rows,inputs)
        for (i,_), x, y in zip(rows,a,b,strict=True):
            if {j:k*v for j,v in x}!={j:h*v for j,v in y}:
                raise ArithmeticError(("changed factor",n,slot,i))
        del old, new
    if total!=saving(n):
        raise ArithmeticError("total charge")
    print(n,"saving",total,"checked representatives",3*len(inputs)*len(rows),flush=True)


def dense(n):
    """Check every output on dense integer data, then multiply and transpose."""
    rand = Random(1776+n)
    left, right, test = ([rand.randint(-9,9) for _ in range(n*n)] for _ in range(3))
    products = []
    for slot,data in enumerate((left,right,test)):
        t = axis(n,slot)
        x = t.apply(data)
        if x!=zero_section.axis(n,slot).apply(data):
            raise ArithmeticError(("factor order",n,slot))
        if slot<2:
            products.append(x)
    got = t.transpose([a*b for a,b in zip(*products,strict=True)])
    want = [sum(left[i*n+k]*right[k*n+j] for k in range(n))
            for j in range(n) for i in range(n)]
    if got!=want:
        raise ArithmeticError(("dense product",n))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bases",nargs="*",type=int)
    for size in parser.parse_args().bases or base.LITA:
        check(size)
        if size in (10,12,16,32):
            dense(size)
