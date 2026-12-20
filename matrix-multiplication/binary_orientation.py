"""Finite checks for the adaptive tree argument in binary-obstruction.md."""
from functools import cache
from itertools import combinations, product

import transported
from weighted_lita import Tape


RAW = tuple(tuple(int(i == j) for j in range(4)) for i in range(4))


def line(v):
    """Normalize a signed vector with entries 0 and ±1."""
    return v if next(x for x in v if x) > 0 else tuple(-x for x in v)


@cache
def directions(slot, code):
    """Read the seven signed rows after swapping binary matrix indices."""
    i,h,j = (code >> k & 1 for k in range(3))
    mask = (2*i+h,2*h+j,2*i+j)[slot]
    t = Tape(4)
    _,t.outputs = transported.factor(slot,t)
    return tuple(zip(*(t.apply(RAW[k ^ mask]) for k in range(4)),strict=True))


@cache
def menu(slot, code):
    rows = tuple(map(line,directions(slot,code)))
    missing = [i for i,u in enumerate(RAW) if u not in rows]
    if len(set(rows)) != 7 or len(missing) != 1:
        raise ArithmeticError("wrong target directions")
    if any(not row[missing[0]] for row in rows if row not in RAW):
        raise ArithmeticError("nonraw row misses pivot")
    return rows


def local():
    for code in range(8):
        terms = tuple(zip(*(directions(s,code) for s in range(3)),strict=True))
        for i,h,j in product(range(4), repeat=3):
            want = int(i//2 == j//2 and i%2 == h//2 and h%2 == j%2)
            if sum(a[i]*b[h]*c[j] for a,b,c in terms) != want:
                raise ArithmeticError((code,i,h,j))
        for slot in range(3):
            menu(slot,code)


def child(code, term):
    # One common orientation for all slots at a node. Different terms
    # of that node route their children to different orientations.
    return (5*code + term + 1) % 8


def targets(slot, depth, code=0):
    if depth == 0:
        yield ()
        return
    for i,v in enumerate(menu(slot,code)):
        for tail in targets(slot,depth-1,child(code,i)):
            yield (v,*tail)


def marks(slot, word):
    """Bit mask of spans to which the wire contributes and first failure."""
    code = mask = 0
    fail = len(word)
    for k,v in enumerate(word):
        if v not in RAW:
            mask |= 1 << k
        if fail == len(word):
            rows = menu(slot,code)
            if v in rows:
                code = child(code,rows.index(v))
            else:
                fail = k
                mask |= 1 << k
    return mask,fail


def projected(word, axis):
    """Support of the integer tensor with one axis deleted, modulo two."""
    bits = 1
    width = 1
    for k,row in enumerate(word):
        if k != axis:
            bits = sum(bits << (i*width) for i,x in enumerate(row) if x)
            width *= 4
    return bits


def spans(slot, depth):
    # Full rank modulo two certifies full rational rank for these integer rows.
    bases = [{} for _ in range(depth)]

    def insert(word):
        mask,fail = marks(slot,word)
        for k,basis in enumerate(bases):
            if mask & (1 << k):
                v = projected(word,k)
                while v:
                    pivot = v.bit_length()-1
                    if pivot not in basis:
                        basis[pivot] = v
                        break
                    v ^= basis[pivot]
        return fail

    for word in product(RAW,repeat=depth):
        insert(word)
    start = sum(map(len,bases))
    terms = set(targets(slot,depth))
    raw = sum(all(w in RAW for w in row) for row in terms)
    if len(terms) != 7**depth or raw != 3**depth or start != 4**depth-raw:
        raise ArithmeticError("unexpected initial span or target count")
    if any(insert(word) != depth for word in terms):
        raise ArithmeticError("failed to recognize a target")
    if any(len(basis) != 4**(depth-1) for basis in bases):
        raise ArithmeticError("short final span")
    return sum(map(len,bases))-start+len(terms)-raw


def gates(slot):
    """Try every signed pair from the local direction pool at depth three.

    All outside factors are common. A projection along the varying axis
    needs one marked input. A projection elsewhere needs both marked.
    The pool includes directions that can fail at an intermediate node.
    """
    pool = set(RAW)
    for code in range(8):
        pool.update(menu(slot,code))
    tests = []
    for a,b in combinations(sorted(pool),2):
        for s in (-1,1):
            v = line(tuple(x+s*y for x,y in zip(a,b,strict=True)))
            if v in pool:
                tests.append((a,b,v))
    cases = set()
    for k in range(3):
        for pair in product(pool,repeat=2):
            data = {u:marks(slot,pair[:k]+(u,)+pair[k:]) for u in pool}
            for a,b,v in tests:
                x,y = data[a][0],data[b][0]
                mask,h = data[v]
                inherited = (x & y) | ((x | y) & (1 << k))
                fresh = mask & ~inherited
                allowed = 0 if h == 3 else 1 << max(k,h)
                if fresh & ~allowed:
                    raise ArithmeticError((k, pair, a,b,v,h))
                cases.add("target" if h == 3 else "before" if h < k else "at" if h == k else "after")
    if cases != {"target","before","at","after"}:
        raise ArithmeticError("incomplete first-failure cases")
    return 3*len(pool)**2*len(tests)


if __name__ == "__main__":
    local()
    for slot in range(3):
        if spans(slot,4) != 2401:
            raise ArithmeticError("unexpected depth-four bound")
        print("Slot",slot,"signed examples",gates(slot),"depth-four bound",2401)
