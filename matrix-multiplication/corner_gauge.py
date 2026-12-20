"""Move the LITA corner by a common additive potential.

Use Y'[b,i,j] = Y[b,i,j]+sign[b]*(lambda_i-lambda_j) with
sign=(1,-1,-1,1), lambda_D=c0[D] and all ordinary potentials zero.
In block b shift all row margins by gamma_b and all column margins
by -gamma_b, then add 2*lambda_D to the last row and subtract it from
the last column. Take gamma_0=-t*(rho_D-lambda_D), gamma_3=t*lambda_D.
These representatives preserve every factor of the pinned tensor.
Apply them only to the first slot, which holds the weighted edges.

The saving is incremental to preweighted_boundary.py. Run with
--source PATH to check a local copy of the pinned generator.
"""
import argparse
from itertools import chain
from random import Random

import path_shear
import preweighted_boundary
import transported_maps
import weighted_lita as base


SIGN = (1,-1,-1,1)


def saving(n):
    """Four D fewer edge scales, one fewer origin scale, two extra sums."""
    if n not in base.LITA:
        raise ValueError("expected a pinned LITA base")
    return 4*(n//2)-1


def left_entries(tape, d, x, rho, c0, c1, g):
    """Replace just the first-slot entries, retaining the original lift."""
    add, total = tape.add, tape.total
    # Keep the original lift verbatim. Replace all subsequent entry gates.
    count, scales = tape.totals.pop("entries")
    if scales or sum(tape.totals["lift"])+count != len(tape.gates):
        raise ArithmeticError("unexpected entry gates")
    del tape.gates[-count:]
    closing, partner, _ = tape.gates[c0[d]-tape.n-1]
    if partner != -c1[d]:
        raise ArithmeticError("missing closure wire")
    y = {}
    delta = add(rho[d], -c0[d])
    for i in range(d):
        for j in range(d):
            y[0,i,j] = g if i == j else total((x[0,i,j],-rho[i],c0[j]))
            y[1,i,j] = total((x[1,i,j],rho[i],c1[j]))
            y[2,i,j] = -g if i == j else add(x[2,i,j],-c0[j])
            y[3,i,j] = g if i == j else add(x[3,i,j],-c1[j])
        y[0,i,d] = add(x[0,i,d],-rho[i])
        y[1,i,d] = total((x[1,i,d],rho[i],closing))
        y[2,i,d] = x[2,i,d]
        y[3,i,d] = add(x[3,i,d],-closing)
        y[0,d,i] = total((x[0,d,i],-delta,c0[i]))
        y[1,d,i] = total((x[1,d,i],delta,c1[i]))
        y[2,d,i] = total((x[2,d,i],-c0[i],-c0[d]))
        y[3,d,i] = total((x[3,d,i],-c1[i],c0[d]))
    y[0,d,d] = add(x[0,d,d],-delta)
    y[1,d,d] = -g
    y[2,d,d] = add(x[2,d,d],-c0[d])
    y[3,d,d] = add(x[3,d,d],-c1[d])
    tape.close("entries")
    return y


def margins(tape, n, slot):
    """Compute shifted margins without restoring unused ordinary rows."""
    d, t = n//2, n//2-2
    add, scale, total = tape.add, tape.scale, tape.total
    g, y, (partial,x,rho,c0,c1,csum) = base.coordinates(tape,n)
    if slot == 0:
        y = left_entries(tape,d,x,rho,c0,c1,g)

    cache = {key: scale(v,-t) for key,v in y.items()
             if key[0] in (0,3) and d in key[1:] and (slot == 0 or key[1] == key[2])}
    rows, cols, shifted = {}, {}, {}
    twice = scale(g,2)
    if slot == 0:
        source = tape.gates[rho[d]-tape.n-1]
        if source[1] is not None or t*source[2] != 1:
            raise ArithmeticError("missing row sum")
        correction = source[0]  # sum of rho[i], already available
        common3 = add(csum,-twice)
        common0 = add(common3,-correction)
    else:
        common3 = common0 = total((csum,scale(c0[d],-t),-twice))
    for b in (0,3):
        rows[b,d] = total([y[b,d,j] for j in range(d)]+[cache[b,d,d]])
        cols[b,d] = total([y[b,j,d] for j in range(d)]+[cache[b,d,d]])
        if slot == 0 and b == 0:
            rows[b,d] = add(rows[b,d],-correction)
            cols[b,d] = add(cols[b,d],correction)
        for i in range(d):
            if slot == 0:
                k = d  # t+2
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


def axis(n, slot, tape, *, complete=False, prepare=margins):
    """One forward map with the old path sharing and boundary circuit."""
    d = n//2
    (g,y,rows,cols,cache,shifted), twice, _, _ = prepare(tape,n,slot)
    start = len(tape.gates)
    yield from base.triangles(d,slot,True,tape,y,cache)
    tape.close("triangles")
    if slot == 0:
        cache = preweighted_boundary.cached_edges(tape,d,y,cache,start)
    start = len(tape.gates)
    yield from path_shear.ordinary(d,slot,tape,g,y,shifted,cols,complete=complete)
    tape.close("ordinary")
    u = [tape.n+1+start+i for i in range(d)]
    if tape.gates[start:start+d] != [(y[1,i,i],g,None) for i in range(d)]:
        raise ArithmeticError("missing diagonal wires")
    yield from preweighted_boundary.closing(
        d,slot,tape,g,y,rows,cols,shifted,twice,u,cache if slot == 0 else None)


def check_prefix(gen,n,slot):
    """Compare all wires symbolically with the prior lift as common input."""
    d = n//2
    old, new = base.Tape(n*n), base.Tape(n*n)
    prior = transported_maps.margins(old,n,slot)
    current,twice,origin,rho = margins(new,n,slot)
    stop = sum(old.totals["lift"])
    if new.gates[:stop] != old.gates[:stop]:
        raise ArithmeticError("changed lift")
    def values(tape):
        v = [None]+[gen._Form({i:1}) for i in range(1,tape.n+stop+1)]
        closing, partner, _ = tape.gates[origin-tape.n-1]
        v[origin] = v[closing]+tape.read(v,partner)
        source = tape.gates[rho-tape.n-1]
        v[rho] = v[source[0]]*source[2]
        for x,y,c in tape.gates[stop:]:
            a = tape.read(v,x)
            v.append(a*c if y is None else a+tape.read(v,y))
        return v
    before, after = values(old), values(new)
    lam = after[origin]*int(slot == 0)
    shift = {0:(2-d)*(after[rho]*int(slot == 0)-lam),3:(d-2)*lam}
    def compare(a,b,offset):
        if new.read(after,b)-old.read(before,a)-offset:
            raise ArithmeticError(("changed wire",n,slot,a,b))
    compare(prior[0],current[0],0*lam)
    if after[twice]-2*after[current[0]]:
        raise ArithmeticError("lost doubled origin")
    for key,a in prior[1].items():
        b,i,j = key
        compare(a,current[1][key],SIGN[b]*((i==d)-(j==d))*lam)
    for k,sign in ((2,1),(3,-1),(5,1)):
        for key,a in prior[k].items():
            if key in current[k]:
                compare(a,current[k][key],sign*(shift[key[0]]+2*(key[1]==d)*lam))
            elif k != 2 or key[1] == d:
                raise ArithmeticError("missing margin")
    for key,a in current[4].items():
        if after[a]-(2-d)*after[current[1][key]]:
            raise ArithmeticError("wrong scaled entry")
    del before, after
    count = len(new.gates)
    prefix_scales = new.scales
    next(base.triangles(d,slot,True,new,current[1],current[4]))
    if len(new.gates)-count != 2+(4*d*d-d if slot == 0 else 0):
        raise ArithmeticError("wrong scale count")
    if (len(old.gates)-count-2*d != (3*d-1 if slot == 0 else 0)
            or old.scales-prefix_scales != (3*d+1 if slot == 0 else 0)):
        raise ArithmeticError("wrong prefix count")


def check_factors(gen,n):
    """Check the potential on independent entries in the pinned formulas.

    All affected triangles have exactly two ordinary vertices in increasing
    order and the corner. Use vertices 0,1,2 with the actual weight 2-D.
    The other triangles are unchanged. Both directions of an ordinary
    pair suffice for the sum of its shifted row and column margins.
    """
    d = n//2
    def sym(key):
        return gen._Form({key:1})
    def proxy(last,move):
        lift = object.__new__(gen._Lift)
        lift.D, lift.t, lift.g = last,d-2,sym("g")
        def entry(b,i,j):
            delta = move*SIGN[b]*((i==last)-(j==last))
            return sym((b,i,j))+delta*sym("potential")
        lift.entry = entry
        def margins(key,sign):
            return {b:[sym((key,b,i))+sign*move*(sym(("gamma",b))+2*(i==last)*sym("potential"))
                       for i in range(last+1)] for b in (0,3)}
        lift.rows, lift.columns = margins("r",1),margins("c",-1)
        return lift
    def factors(move):
        full = proxy(d,move)
        pair = proxy(2,move)
        return chain(gen._triangles(pair),gen._ordinary_edges(pair),
                     gen._boundary_edges(full),gen._center(full))
    for i,(old,new) in enumerate(zip(factors(0),factors(1),strict=True)):
        if any(x-y for x,y in zip(old,new,strict=True)):
            raise ArithmeticError(("factor changed",n,i))
    if i+1 != 16+24+26*d+10:
        raise ArithmeticError("factor coverage")


def product(n):
    """Check the complete circuit and the test adjoint on a dense input."""
    import boundary_origin
    import center_origin
    rng = Random(327+n)
    a,b = ([rng.randint(-8,8) for _ in range(n*n)] for _ in range(2))
    cost = 0
    for s in range(3):
        tape = base.Tape(n*n)
        tape.outputs = list(axis(n,s,tape))
        cost += len(tape.gates)
        if len(tape.outputs) != base.LITA[n][0]:
            raise ArithmeticError("changed term count")
        if s == 0:
            left = tape.apply(a)
        if s == 1:
            right = tape.apply(b)
    got = tape.transpose([x*y for x,y in zip(left,right,strict=True)])
    if got != [sum(a[i*n+k]*b[k*n+j] for k in range(n)) for j in range(n) for i in range(n)]:
        raise ArithmeticError("incorrect matrix product")
    r = base.LITA[n][0]
    ref = (sum(map(sum,boundary_origin.stages(n).values())) + r - n*n
           -path_shear.saving(n)-center_origin.saving(n)-preweighted_boundary.saving(n))
    if cost+r-n*n != ref-saving(n):
        raise ArithmeticError(("wrong total",n,cost+r-n*n,ref-saving(n)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",required=True)
    parser.add_argument("sizes",nargs="*",type=int)
    args = parser.parse_args()
    gen = base.generator(args.source)
    for n in args.sizes or base.LITA:
        for slot in range(3):
            check_prefix(gen,n,slot)
        check_factors(gen,n)
        if n <= 16:
            product(n)
        print(n, saving(n), "operations saved")
