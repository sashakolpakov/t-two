"""Move the inner lift before the outer triangles. Check one slot at a time."""
from math import comb


def front(d,pin=True):
    """Prefix charge, live coordinates per slot, and suffix recomputation."""
    if not pin:
        return 48*d*d-2*d+28, 4*d*d+8*d+7, 12*d*(d-1)+15*d
    return 48*d*d+d+64, 4*d*d+8*d+9, 12*d*(d-1)+15*d+2+(d==5)


def triangles(h):
    terms = 16*comb(h+1,3)
    # 6T-6P sums and 4P left scales, including the closing weight.
    return terms, 4*h*h+3*h, 6*terms-2*h*(h-1)


def exchange(a,v,b,j):
    """Extra linear saving per real coordinate over the improved pinned maps."""
    T,X,C = triangles(a//2)
    F,K,D = front(b//2)
    t = (1+(v-1)//(b<<j))<<j
    S = b*t
    # Each old child could discard the padded test outputs before returning
    # to the parent. Charge for losing that separate transpose correction.
    return ((T-X)*(F*t*t+3*j*S*S//4)-T*D*t*t-C*(K*t*t-v*v)
            -T*(S*S-v*v))


def inspect(tape,d,slot,pin=True):
    T,X,_ = triangles(d)
    p = d*(d-1)
    stages = tape.totals
    if stages["triangles"]!=(2*T-2*p,4*p if slot==0 else 0):
        raise ArithmeticError("triangle additions and scales")
    prefix = sum(sum(stages[name]) for name in ("ordinary inputs","border","margins"))
    cut = tape.n+prefix
    size = sum(stages["triangles"])
    end = cut+size

    def inputs(i,j,first,last):
        live = set()
        for index in range(i,j):
            x,y,_ = tape.gates[index]
            for wire in (x,y):
                if wire and abs(wire)<=cut:
                    live.add(abs(wire))
        for index in range(first,last):
            wire = abs(tape.outputs[index])
            if wire<=cut:
                live.add(wire)
        return live

    a = inputs(prefix,prefix+size,0,T)
    b = inputs(prefix+size,len(tape.gates),T,len(tape.outputs))
    if len(a)!=X or len(a|b)!=front(d,pin)[1]:
        raise ArithmeticError(("cut widths",d,slot,len(a),len(a|b)))
    # A triangle temporary must never feed an unmodified outer term.
    for index in range(prefix+size,len(tape.gates)):
        x,y,_ = tape.gates[index]
        if cut<abs(x)<=end or cut<abs(y or 0)<=end:
            raise ArithmeticError("triangle temporary escapes")
    if any(cut<abs(x)<=end for x in tape.outputs[T:]):
        raise ArithmeticError("triangle output escapes")
    return prefix,size


def sample(tape,seed):
    """Streaming modular smoke check of every signed output, including paths."""
    from array import array
    from random import Random
    rng = Random(seed)
    p = 1000000007
    coeff = {c:int(c.numerator)*pow(int(c.denominator),-1,p)%p
             for c in tape.gates.values if c is not None}
    values = array("I",[0])
    values.extend(rng.randrange(p) for _ in range(tape.n))
    def read(k):
        return values[k] if k>0 else -values[-k]
    for x,y,c in tape.gates:
        values.append((read(x)+read(y) if y else coeff[c]*read(x))%p)
    return array("I",(read(x)%p for x in tape.outputs))


def check(n,pin=True):
    from path_sums import check_paths
    from shear_potential import axis
    f = c = extra = 0
    for slot in range(3):
        old = axis(n,slot,pin)
        reference = sample(old,3*n+slot)
        extra -= len(old.gates)
        del old
        tape = axis(n,slot,pin,narrow=True)
        check_paths(tape,n,slot,not pin)
        if sample(tape,3*n+slot)!=reference:
            raise ArithmeticError(("signed factors",n,slot))
        x,y = inspect(tape,n//2,slot,pin)
        f += x
        c += y
        extra += len(tape.gates)
        del tape,reference
    F,K,D = front(n//2,pin)
    T,X,C = triangles(n//2)
    if (f,c,extra)!=(F,C,D):
        raise ArithmeticError((n,f,c,extra,F,C,D))
    print("base",n,"pinned" if pin else "free","front",F,K,D,"triangles",T,X,C,flush=True)


if __name__=="__main__":
    import sys
    for side in list(map(int,sys.argv[1:])) or range(10,65,2):
        for pinned in (True,False):
            check(side,pinned)
