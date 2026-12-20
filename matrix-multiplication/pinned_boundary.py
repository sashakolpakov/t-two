"""Reassociate the pinned lift and close with shared weighted border pairs."""
import argparse
from array import array
from fractions import Fraction
from math import comb
from random import Random

import fixed_origin
import shared_lift
import zero_section
from weighted_lita import LITA


def saving(n):
    """Incremental map saving relative to fixed_origin at an untransported base."""
    if n not in LITA:
        raise ValueError("expected an even pinned order")
    return 12*(n//2)+12


def _rewrite(raw,n,slot):
    d = n//2
    dest = zero_section.compact(raw.n)
    end = raw.n
    ends = {}
    for name,counts in raw.totals.items():
        end += sum(counts)
        ends[name] = end

    def gate(w):
        return raw.gates[w-raw.n-1]

    # e_i is replaced by the signed x3 diagonal. V's sum now gives W.
    # Reverse the last sum and use V=W-U in the closing row.
    final = ends["ordinary inputs"]-8*d*(d-1)+3
    W = final-2
    U,V,_ = gate(W)
    e = range(raw.n+d+11,raw.n+2*d+11)
    alias = {i:gate(i)[0] for i in e}
    rules = {W:(V,-U,None),final:(V,None,gate(final)[2])}
    changed = 0
    for i in range(ends["ordinary inputs"]+1,ends["border"]+1):
        a,b,c = gate(i)
        if a in e:
            m = i-1-int(slot==0)
            if gate(m)!=(a-d,-b,None):
                raise ArithmeticError("unexpected border translation")
            rules[i] = a,-m,None
            changed += 1
    if changed!=d or gate(ends["margins"]-3)!=(U,-V,None):
        raise ArithmeticError("unexpected diagonal totals")
    rules[ends["margins"]-3] = U,-W,None

    # Refer to the existing boundary's common header and each repeated
    # label group. The four ordered path sums precede the half-scales.
    start = ends["ordinary"]
    weighted = slot==0
    head,width = (21,62) if weighted else (16,49)
    if ends["boundary"]!=start+head+width*d:
        raise ArithmeticError("unexpected boundary layout")
    z,g,_ = gate(start+1)
    a,b,_ = gate(-z)
    if b!=g:
        raise ArithmeticError("unexpected corner")
    alias[start+1] = -a                 # y2dd+g=-(q+r)
    r0 = start+(5 if weighted else 4)
    alias[r0] = gate(r0)[1]             # transfer 2G to the double of ap
    G = start+11 if weighted else g
    extra = end
    def extend(gate):
        nonlocal extra
        extra += 1
        rules[extra] = gate
        return extra

    for i in range(d):
        h = start+head+i*width
        def local(k):
            # Local wire numbers in the first copy of the old gate group.
            return h+k-head
        cf = local(24 if weighted else 19)
        ab = local(33 if weighted else 26)
        bfp = local(40 if weighted else 32)
        dblp = local(29 if weighted else 23)
        p = local(47 if weighted else 38)
        rules[dblp] = p,None,2
        alias[local(36 if weighted else 28)] = -cf
        T = local(56 if weighted else 46)
        Q = extend((T,G,None))
        if weighted:
            at = ends["ordinary inputs"]+i*(4*d-6)
            for wire,length in zip((local(45),ab,cf,bfp),(d-2,d-1,d-2,d-1),strict=True):
                at += length
                alias[wire] = -at
            rules[local(69)] = cf,-dblp,None
            for target,w in ((local(68),ab),(local(77),bfp)):
                rules[target] = Q,extend((w,None,-2)),None
        else:
            half = extend((Q,None,Fraction(1,2)))
            rules[local(56)] = ab,-half,None
            rules[local(61)] = bfp,-half,None

    # Copy the prefix in order. The boundary needs a new topological order,
    # since p is now used before its previous definition.
    wires = {}
    def visit(w):
        if w<0:
            return -visit(-w)
        if w<=raw.n:
            return w
        if w in alias:
            return visit(alias[w])
        if w<=start and w not in rules:
            return w-d*int(w>=e.stop)
        if w not in wires:
            a,b,c = rules[w] if w in rules else gate(w)
            wires[w] = dest.scale(visit(a),c) if b is None else dest.add(visit(a),visit(b))
        return wires[w]

    close = {v:k for k,v in ends.items()}
    for i in range(raw.n+1,start+1):
        if i in rules:
            visit(i)
        elif i not in alias:
            a,b,c = gate(i)
            dest.gates.append((visit(a),visit(b) if b else None,c))
            dest.scales += int(b is None)
        if i in close:
            dest.close(close[i])
    dest.outputs = array("i",map(visit,raw.outputs))
    dest.close("boundary and center")
    if (len(raw.gates)-len(dest.gates)!=((8 if weighted else 2)*d+4)
            or raw.scales-dest.scales!=(2*d+1 if weighted else 1)):
        raise ArithmeticError(("charge",n,slot,len(raw.gates)-len(dest.gates)))
    return dest


def axis(n,slot,*,formal=False):
    return _rewrite(fixed_origin.axis(n,slot,formal=formal),n,slot)


def check(n):
    d = n//2
    rows = list(shared_lift._rows(d))
    inputs = [i*n+j+k for i in (0,d) for j in (0,d) for k in (0,1)]+[n*n]
    rng = Random(271+n)
    if n<=16:
        left,right,test = ([rng.randint(-7,7) for _ in range(n*n)] for _ in range(3))
        factors = []
    count = 0
    for slot in range(3):
        old = fixed_origin.axis(n,slot,formal=True)
        a,p = zero_section.linear_forms(old,rows,inputs)
        new = _rewrite(old,n,slot)
        del old
        zero_section.check_paths(new.outputs,n,slot)
        b,q = zero_section.linear_forms(new,rows,inputs)
        del new
        for (i,_),x,y in zip(rows,a,b,strict=True):
            if {j:q*v for j,v in x}!={j:p*v for j,v in y}:
                raise ArithmeticError(("factor",n,slot,i))
        old = fixed_origin.axis(n,slot)
        new = _rewrite(old,n,slot)
        count += len(old.gates)-len(new.gates)
        first = 16*comb(d+1,3)+6
        for i in range(first,first+12*(d*(d-1)-1),12):
            for k in range(3):
                h,e = (k+1)%3,(slot+k)%3
                x,y = (k,3+k,9+h,6+h)[e:e+2]
                if new.outputs[i+x]!=(-1,1,-1)[e]*new.outputs[i+y]:
                    raise ArithmeticError(("pinned path",n,slot,i))
        if n<=16:
            v = (left,right,test)[slot]
            values = new.apply(v)
            if old.apply(v)!=values:
                raise ArithmeticError("dense comparison")
            if slot<2:
                factors.append(values)
            else:
                got = new.transpose([a*b for a,b in zip(*factors,strict=True)])
                want = [sum(left[i*n+k]*right[k*n+j] for k in range(n))
                        for j in range(n) for i in range(n)]
                if got!=want:
                    raise ArithmeticError("dense transpose")
        del old,new
    if count!=saving(n):
        raise ArithmeticError("total charge")
    print(n,"saved",count,"checked",3*len(inputs)*len(rows),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bases",nargs="*",type=int)
    for n in parser.parse_args().bases or (10,12,16):
        check(n)
