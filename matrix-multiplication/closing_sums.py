"""Share the lifted totals across the four LITA closing margins.

The entrypoint margins(tape,n,slot) fits corner_gauge.axis(...,prepare=margins).
It retains the four gates defining the old origin, including their wire numbers.
The linear identities also apply at zero origin. See closing-sums.md.
"""
import argparse
from random import Random

import corner_gauge
import weighted_lita as base


def saving(n):
    """Incremental charge reduction across all three slots before transport."""
    if n not in base.LITA:
        raise ValueError("expected a pinned LITA base")
    return 9*(n//2)-24


def _halves(tape, d, x):
    """Reassociate the existing sum under the final corner scale, in place."""
    def gate(i):
        return tape.gates[i-tape.n-1]

    total, other, k = gate(x[0,d,d])
    if other is not None or k*2*(d-2) != 1:
        raise ArithmeticError("unexpected corner scale")
    s0 = total-d
    # First D entries and last D entries originally form one running sum.
    cursor = x[0,0,d]
    for i,v in enumerate([x[0,j,d] for j in range(1,d)]+[x[2,j,d] for j in range(d)],
                         s0-d+2):
        if gate(i) != (cursor,v,None):
            raise ArithmeticError("unexpected corner accumulation")
        cursor = i
    s3 = x[2,0,d]
    for i in range(1,d):
        tape.gates[s0+i-tape.n-1] = (s3,x[2,i,d],None)
        s3 = s0+i
    tape.gates[total-tape.n-1] = (s0,s3,None)
    return s0,s3


def margins(tape, n, slot):
    """Equivalent margin outputs, using three fewer sums over D letters per slot."""
    d, t = n//2, n//2-2
    add, scale, total = tape.add, tape.scale, tape.total
    g,y,(partial,x,rho,c0,c1,csum) = base.coordinates(tape,n)
    s0,s3 = _halves(tape,d,x)
    if g != n*n+8*d*d+2*d+4:
        raise ArithmeticError("origin index changed")
    if slot == 0:
        y = corner_gauge.left_entries(tape,d,x,rho,c0,c1,g)

    # The right and test slots no longer consume their scaled (0,D,D).
    cache = {key: scale(v,-t) for key,v in y.items()
             if key[0] in (0,3) and d in key[1:] and (slot == 0 or key == (3,d,d))}
    twice = scale(g,2)
    rows = {(3,d):total([y[3,d,j] for j in range(d)]+[cache[3,d,d]])}
    cols, shifted = {}, {}
    if slot == 0:
        source = tape.gates[rho[d]-tape.n-1]
        if source[1] is not None or t*source[2] != 1:
            raise ArithmeticError("missing row sum")
        common3 = add(csum,-twice)
        common0 = add(common3,-source[0])
        closing,partner,_ = tape.gates[c0[d]-tape.n-1]
        if partner != -c1[d]:
            raise ArithmeticError("missing closure wire")
        cols[0,d] = add(s0,cache[0,d,d])
        cols[3,d] = total((s3,scale(closing,-d),cache[3,d,d]))
        rows[0,d] = total((scale(csum,2),scale(c0[d],4),scale(rho[d],-d),-rows[3,d]))
    else:
        common = add(csum,scale(c0[d],-t))
        common3 = common0 = add(common,-twice)
        h = add(s0,scale(x[0,d,d],-t))
        cols[0,d] = add(h,scale(c0[d],2))
        cols[3,d] = add(-h,scale(c1[d],-2))
        rows[0,d] = add(scale(add(common,-rho[d]),2),-rows[3,d])

    # Same ordinary margins as corner_gauge, preserving every shared path.
    for b in (0,3):
        for i in range(d):
            if slot == 0:
                k = d
                if b == 3:
                    cache[2,i,d] = scale(y[2,i,d],-t)
                last = cache[0 if b == 0 else 2,i,d]
                lower = cache[b,d,i]
            else:
                k = 2
                last = scale(x[b,i,d],-t)
                lower = scale(x[b,d,i],-t)
            z = total((partial["r",b,i],last,common0 if b == 0 else common3))
            shifted[b,i] = add(z,scale(rho[i],-k)) if b == 0 else z
            cols[b,i] = total((partial["c",b,i],lower,
                               scale(c0[i],k) if b == 0 else scale(c1[i],-k)))
    tape.close("margins")
    return (g,y,rows,cols,cache,shifted), twice, c0[d], rho[d]


def coefficients(tape, output):
    """One exact coefficient row at a time, by reverse propagation."""
    weights = [0]*(tape.n+len(tape.gates)+1)
    weights[abs(output)] = 1 if output>0 else -1
    for i in range(len(weights)-1,tape.n,-1):
        amount = weights.pop()
        if not amount:
            continue
        x,y,c = tape.gates[i-tape.n-1]
        if y is None:
            amount *= c
        else:
            weights[abs(y)] += amount if y>0 else -amount
        weights[abs(x)] += amount if x>0 else -amount
    return weights[1:]


def check_prefix(n,slot):
    d = n//2
    old,new = base.Tape(n*n),base.Tape(n*n)
    a,aa,ab,ac = corner_gauge.margins(old,n,slot)
    b,ba,bb,bc = margins(new,n,slot)
    g = a[0]
    if g != b[0] or old.gates[g-old.n-4:g-old.n] != new.gates[g-new.n-4:g-new.n]:
        raise ArithmeticError("changed origin gates")
    if (len(old.gates)-len(new.gates),new.scales-old.scales) != (3*d-8,4 if slot==0 else 3):
        raise ArithmeticError("margin bill")
    for k in (2,3):
        for block in (0,3):
            key = block,d
            if coefficients(old,a[k][key]) != coefficients(new,b[k][key]):
                raise ArithmeticError(("changed margin",n,slot,k,key))
    # An independent dense check on all outputs, including unchanged wires.
    for t,pack,tail in ((old,a,(aa,ab,ac)),(new,b,(ba,bb,bc))):
        t.outputs = [g,*tail]
        for k in range(1,6):
            t.outputs.extend(pack[k][key] for key in sorted(b[k]))
    rng = Random(6027+n+slot)
    raw = [rng.randint(-1000,1000) for _ in range(n*n)]
    if old.apply(raw) != new.apply(raw):
        raise ArithmeticError("changed prefix outputs")


def check_product(n):
    rng = Random(4058+n)
    a,b = ([rng.randint(-13,13) for _ in range(n*n)] for _ in range(2))
    for slot in range(3):
        old,new = base.Tape(n*n),base.Tape(n*n)
        old.outputs = list(corner_gauge.axis(n,slot,old))
        new.outputs = list(corner_gauge.axis(n,slot,new,prepare=margins))
        if len(old.gates)-len(new.gates) != saving(n)//3:
            raise ArithmeticError("whole circuit charge")
        if slot < 2:
            data = (a,b)[slot]
            values = new.apply(data)
            if values != old.apply(data):
                raise ArithmeticError("changed forward factors")
            if slot == 0:
                left = values
            else:
                right = values
        else:
            points = [u*v for u,v in zip(left,right,strict=True)]
            answer = new.transpose(points)
            if answer != old.transpose(points):
                raise ArithmeticError("changed transpose")
            if answer != [sum(a[i*n+h]*b[h*n+j] for h in range(n))
                          for j in range(n) for i in range(n)]:
                raise ArithmeticError("changed product")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes",type=int,nargs="*")
    args = parser.parse_args()
    for n in args.sizes or base.LITA:
        for slot in range(3):
            check_prefix(n,slot)
        if n <= 16:
            check_product(n)
        print(n, saving(n), "operations saved")
