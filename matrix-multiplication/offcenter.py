"""Check the independent rank-four faces in offcenter.md, offline."""
from itertools import product

from binary_orientation import RAW, directions, line, menu
import mixed_binary as mixed


def kron(x, y):
    return tuple(a*b for a in x for b in y)


def all_wires(tape):
    """All 64 inputs and every intermediate, normalized up to signs."""
    rows = [None]
    for j in range(tape.n):
        rows.append(tuple(int(i == j) for i in range(tape.n)))
    for a, b, scale in tape.gates:
        if scale is not None:
            raise ArithmeticError("unexpected scale")
        i, j = abs(a), abs(b)
        u, v = (1 if a > 0 else -1), (1 if b > 0 else -1)
        rows.append(tuple(u*x + v*y for x, y in zip(rows[i], rows[j])))
    return {line(row) for row in rows[1:]}


def uniform(slot, depth):
    """External changes in axis order, then internal maps in axis order."""
    seven = menu(slot, 0)
    core = tuple(v for v in seven if v in RAW) + (seven[4],)
    available = set()
    for first, second in ((core, RAW), (seven, core)):
        for i in range(depth+1):
            for word in product(*([first]*i + [second]*(depth-i))):
                v = (1,)
                for factor in word:
                    v = kron(v, factor)
                available.add(v)
    if len(available) != 4**depth + {2: 41, 3: 327}[depth]:
        raise ArithmeticError("wrong uniform count")
    return available


def free_lines(wires, prefix):
    """Projective tail directions actually available with this exact prefix."""
    pivot = prefix.index(1)
    result = set()
    for word in wires:
        tail = word[4*pivot:4*pivot+4]
        if any(tail) and word == kron(prefix, tail):
            result.add(line(tail))
    return result


def check_grid(rows):
    """For each rank-one direction take its two projective factors."""
    edges = set()
    for a, b, c, d in rows:
        if a*d == b*c:
            left = line((a, c) if a or c else (b, d))
            right = line((a, b) if a or b else (c, d))
            edges.add((left, right))
    for k in (0, 1):
        vertices = {e[k] for e in edges}
        if len(vertices) != 3 or any(sum(e[k] == v for e in edges) != 2 for v in vertices):
            raise ArithmeticError("expected a six-cycle")


def check_face(slot, mask, free, raw):
    """Use exactly four products. The two companions index rows and columns."""
    a, b, c, d = RAW
    e, f = (1, 0), (0, 1)
    if raw:
        terms = ((a,e,e), (b,e,f), (c,f,e), (d,f,f))
    elif slot == 0:
        terms = ((a,e,e), (b,e,f), ((0,0,1,1),f,e), (d,f,(-1,1)))
    elif slot == 1:
        terms = ((a,e,(1,1)), ((-1,1,0,0),e,f), (c,f,e), (d,f,f))
    else:
        terms = ((a,e,e), (b,(1,-1),f), (c,f,e), ((0,1,0,1),f,f))
    terms = [(tuple(m[k^mask] for k in range(4)),
              tuple(u[i^(mask//2)] for i in range(2)),
              tuple(v[j^(mask%2)] for j in range(2))) for m, u, v in terms]
    if any(line(m) not in free for m, _, _ in terms):
        raise ArithmeticError("unavailable interior direction")
    for k, i, j in product(range(4), range(2), range(2)):
        if sum(m[k]*u[i]*v[j] for m,u,v in terms) != int(k == 2*i+j):
            raise ArithmeticError("incorrect face identity")
    count = sum(sum(bool(x) for x in w) == 2 for _, u, v in terms for w in (u, v))
    if count != int(not raw):
        raise ArithmeticError("wrong face addition count")


def coverage(coupled):
    totals = []
    for slot in range(3):
        if coupled:
            tape = mixed.encoder(slot)
            mixed.verify(slot, tape)
            wires = all_wires(tape)
        else:
            wires = uniform(slot, 3)
        count = 0
        for i, j in product(range(7), repeat=2):
            code = mixed.FLIPS.get((i, j), 0) if coupled else 0
            r, h, c = (code >> bit & 1 for bit in range(3))
            mask = (2*r+h, 2*h+c, 2*r+c)[slot]
            prefix = kron(menu(slot, 0)[i], menu(slot, 0)[j])
            base = set(menu(slot, code))
            check_grid(base)
            free = free_lines(wires, prefix)
            raw = set(RAW) <= free
            if free != (base | set(RAW) if raw else base):
                raise ArithmeticError("unclassified free direction", slot, i, j)
            check_face(slot, mask, free, raw)
            count += raw
        totals.append(count)
    return tuple(totals)


def excess(a, b, c, coupled):
    """Operation excess over the two-level bill before charging any faces."""
    delta = (ab := a*b) + (bc := b*c) + a*c
    return 163*delta - 98*a*b*c - ((ab+bc) if coupled else 0)


def direct(n):
    return (2*n-1)*n*n


def check():
    mixed.local()
    for s in range(3):
        uniform(s, 2)
    original = 49*direct(11)+156*11**2
    border = direct(45)-direct(44)
    if (original, original+border) != (143385, 155178):
        raise ArithmeticError("reference")
    for coupled in (False, True):
        for a, b, c in product(range(1, 6), repeat=3):
            if min(a,b,c) < 5 and excess(a,b,c,coupled) <= 0:
                raise ArithmeticError("smaller pairing cannot improve")
        taps = coverage(coupled)
        if taps != ((14,14,16) if coupled else (16,16,16)):
            raise ArithmeticError("unexpected free raw directions", taps)
        rank = 49*(11**3-5**3)
        forward = 3*41*21 + 25*(3*327-2*coupled)
        before = 2*rank+forward-44**2
        if before != original+excess(5,5,5,coupled):
            raise ArithmeticError("third-axis bill")
        correction = 5*(3*49-sum(taps))
        total = before+correction
        if total != original+(440 if coupled else 470):
            raise ArithmeticError("wrong face bill")
        print("coupled" if coupled else "uniform", "taps", taps,
              "before", before, "correction", correction,
              "at 44", total, "at 45", total+border)
    if original+excess(5,5,5,False)+5*3*49 != 144095:
        raise ArithmeticError("interface-only price")


if __name__ == "__main__":
    check()
