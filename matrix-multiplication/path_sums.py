"""Share the first addition of two border sums with the ordinary paths.

The source is pinned_boundary. See path-sums.md for the identities and
run python3 -B -S path_sums.py 10 12 16 32 to verify the indicated bases.
"""
import argparse
from array import array
from fractions import Fraction
from math import comb
from random import Random

import pinned_boundary
import zero_section
from weighted_lita import LITA


def saving(n):
    """Incremental reduction over pinned_boundary before binary extensions."""
    if n not in LITA:
        raise ValueError("expected an even pinned base from 10 to 64")
    return 6*(n//2)+2


def _rewrite(source, n, slot, formal):
    d = n//2
    ends = {}
    last = source.n
    for stage, counts in source.totals.items():
        last += sum(counts)
        ends[stage] = last
    if last != source.n + len(source.gates):
        raise ArithmeticError("incomplete stage totals")

    def gate(w):
        return source.gates[w-source.n-1]

    replacements = {}
    private = set()
    first_add = {}
    for i in range(d):
        k = (i+2) % d
        if k == i or {i,k} == {0,1}:
            raise ArithmeticError("exceptional path")
        start = ends["ordinary inputs"]+i*(4*d-6)
        for skip in (d-2, 3*d-5):
            # The four lengths in gates are d-2, d-1, d-2, d-1.
            lo = start+skip+1
            hi = lo+d-2
            terms = [gate(lo)[0]]
            for w in range(lo, hi+1):
                x, y, c = gate(w)
                if c is not None or not y or (w != lo and x != w-1):
                    raise ArithmeticError("unexpected sum shape")
                terms.append(y)
            diagonal = -(i*n+d+i+1)
            if terms[i] != diagonal or any(abs(x) > ends["ordinary inputs"] for x in terms):
                raise ArithmeticError("wrong diagonal or late dependency")
            # Retain every signed operand, with the chosen pair first.
            order = [k,i]+[j for j in range(d) if j not in (k,i)]
            if sorted(order) != list(range(d)):
                raise ArithmeticError("not a permutation")
            pair = terms[k], diagonal
            first_add[pair] = lo
            replacements[lo] = pair
            for w,j in enumerate(order[2:], lo+1):
                replacements[w] = w-1, terms[j]
            # Only the final sum has the same meaning after reordering.
            private.update(range(lo,hi))

    alias = {}
    for w in range(ends["triangles"]+1, ends["ordinary"]+1):
        x, y, c = gate(w)
        if c is None and (x,y) in first_add:
            alias[w] = first_add.pop((x,y))
    if first_add or len(alias) != 2*d:
        raise ArithmeticError("missing path sum")

    if slot != 0:
        # Unweighted closing maps form -3g. In the formal version the
        # last input is the numerator, otherwise it is a computed wire.
        g = source.n+9
        numerator = source.n if formal else g-1
        if gate(g) != (numerator,None,Fraction(1,3)):
            raise ArithmeticError("wrong pin")
        bias, = (w for w in range(ends["ordinary"]+1,last+1)
                 if gate(w) == (g,None,-3))
        alias[bias] = -numerator

    dest = zero_section.compact(source.n)
    live = array("i", range(source.n+1))
    stage_ends = {v:k for k,v in ends.items()}

    def read(w):
        return live[w] if w > 0 else -live[-w]

    def external(w):
        if abs(w) in private:
            raise ArithmeticError("external use of a changed partial sum")
        return read(w)

    for w in range(source.n+1,last+1):
        x, y, c = gate(w)
        if w in replacements:
            # The only old private input allowed here is the preceding
            # partial sum in this same chain. Its shape was checked above.
            a, b = replacements[w]
            value = dest.add(read(a),read(b))
        elif w in alias:
            # Replaced ordinary gates read only the original summands.
            if abs(x) in private or (y and abs(y) in private):
                raise ArithmeticError("unexpected use by a removed gate")
            value = read(alias[w])
        elif y is None:
            value = dest.scale(external(x),c)
        else:
            value = dest.add(external(x),external(y))
        live.append(value)
        if w in stage_ends:
            dest.close(stage_ends[w])
    dest.outputs = array("i",map(external,source.outputs))
    delta = len(source.gates)-len(dest.gates), source.scales-dest.scales
    if delta != (2*d+int(slot != 0), int(slot != 0)):
        raise ArithmeticError(("slot saving",n,slot,delta))
    return dest


def axis(n,slot,*,formal=False):
    """Same signed target rows and product order as pinned_boundary.axis."""
    return _rewrite(pinned_boundary.axis(n,slot,formal=formal),n,slot,formal)


def check_paths(tape,n,slot,formal):
    if len(tape.outputs) != LITA[n][0]+6*formal:
        raise ArithmeticError("product count")
    if formal:
        zero_section.check_paths(tape.outputs,n,slot)
        return
    d = n//2
    first = 16*comb(d+1,3)+6
    for i in range(first,first+12*(d*(d-1)-1),12):
        for k in range(3):
            h,e = (k+1)%3,(slot+k)%3
            a,b = (k,3+k,9+h,6+h)[e:e+2]
            if tape.outputs[i+a] != (-1,1,-1)[e]*tape.outputs[i+b]:
                raise ArithmeticError(("pinned path", n,slot,i))


def check(n):
    rng = Random(117+n)
    for formal in (False,True):
        count = 0
        factors = []
        for slot in range(3):
            old = pinned_boundary.axis(n,slot,formal=formal)
            new = _rewrite(old,n,slot,formal)
            count += len(old.gates)-len(new.gates)
            check_paths(new,n,slot,formal)
            if n <= 16:
                vector = [rng.randint(-7,7) for _ in range(old.n)]
                values = new.apply(vector)
                if values != old.apply(vector):
                    raise ArithmeticError("dense factor mismatch")
                if not formal:
                    if slot < 2:
                        factors.append((vector,values))
                    else:
                        (x,u),(y,v) = factors
                        actual = new.transpose([a*b for a,b in zip(u,v,strict=True)])
                        expected = [sum(x[i*n+k]*y[k*n+j] for k in range(n))
                                    for j in range(n) for i in range(n)]
                        if actual != expected:
                            raise ArithmeticError("dense transpose mismatch")
            del old,new
        if count != saving(n):
            raise ArithmeticError("total saving")
    print(n, "products", LITA[n][0], "saved", saving(n), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bases",nargs="*",type=int)
    for n in parser.parse_args().bases or (10,12,16):
        check(n)
