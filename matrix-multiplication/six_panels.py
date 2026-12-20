"""Six independent rectangular products on six weighted torsors."""
from functools import cache
from itertools import product

# Each integer is a mask of the two omitted labels.
ROWS = ((5,10,48), (6,17,40), (9,20,34), (10,33,20), (17,36,10), (18,40,5))
TREES = ((((5,3),1),((4,2),0)), ((((5,4),3),(2,1)),0), (((5,3),(4,2)),(1,0)))
SLOTS = range(3)


def joins(s):
    result = []
    def walk(node):
        if isinstance(node, int):
            return 1 << node, ROWS[node][s]
        a, u = walk(node[0])
        b, v = walk(node[1])
        if a & b:
            raise ArithmeticError("duplicated leaf")
        result.append((a, b, u & v))
        return a | b, u & v
    if walk(TREES[s]) != (63,0):
        raise ArithmeticError("missing leaf or constant axis")
    return result


@cache
def polynomials():
    if any(a|b|c != 63 or {a.bit_count(),b.bit_count(),c.bit_count()} != {2}
           for a,b,c in ROWS):
        raise ArithmeticError("invalid partition")
    for i,j,k in product(range(6), repeat=3):
        if (ROWS[i][0] | ROWS[j][1] | ROWS[k][2] == 63) != (i == j == k):
            raise ArithmeticError("mixed partition")
    trees = [joins(s) for s in SLOTS]
    counts = [[0]*7 for _ in range(4)]
    for word in product(range(4), repeat=6):
        excluded = [sum(1 << j for j,x in enumerate(word) if x == s) for s in SLOTS]
        live = [sum(1 << i for i,row in enumerate(ROWS) if row[s]&d == d)
                for s,d in enumerate(excluded)]
        if not all(live):
            continue
        ordinary = word.count(3)
        counts[0][ordinary] += 1
        for s in SLOTS:
            for a,b,omit in trees[s]:
                if not (omit & sum(excluded)) and a & live[s] and b & live[s]:
                    counts[s+1][ordinary-omit.bit_count()] += 1
    return tuple(tuple(row) for row in counts)


@cache
def cost(t):
    if t < 2 or t % 2:
        raise ValueError("use an even length")
    r, *h = [sum(c*(t-1)**j for j,c in enumerate(row)) for row in polynomials()]
    stem = 6*(t-1)*((t+1)**4-t**4)
    return r, tuple(v+stem for v in h)


def panel(x, y, z, w, t):
    """Partition the two long axes into six boxes. Merge contracted pieces."""
    q = t*t
    r, maps = cost(t)
    short = min(x,y,z)
    choices = []
    for a in (1,2,3,6):
        for b in (1,2,3,6):
            if 6 % (a*b):
                continue
            c = 6//(a*b)
            if any(length == short and parts > 1
                   for length,parts in ((x,a),(y,b),(z,c))):
                continue
            i,h,j = ((u-1)//(d*q)+1 for u,d in ((x,a),(y,b),(z,c)))
            areas = (i*h,h*j,i*j)
            # Assign the cheapest forward map to the largest operand.
            linear = sum(v*u for v,u in zip(sorted(maps), sorted(areas, reverse=True)))
            point = (2*h-1)*i*j
            if w == 2:
                point = 3*point+i*h+h*j+2*i*j
            total = r*point+w*(linear+(r-6*q*q)*i*j+(b-1)*x*z)
            choices.append((total,(a,b,c),(i,h,j)))
    return min(choices)


def border(n, s, w, t):
    d = n-s
    if d < 1 or d*8 > n:
        raise ValueError("outside the common core range")
    parts = [panel(x,y,z,w,t) for x,y,z in ((n,d,n),(d,s,n),(s,s,d))]
    return sum(p[0] for p in parts)+w*n*n, parts


def check():
    if cost(16) != (30121236, (33988590,53107500,53107500)):
        raise ArithmeticError("costs at length 16")
    print("216 choices and 4096 exclusion patterns verified", polynomials())
    n, s = 16640, 16384
    extra, parts = border(n, s, 2, 16)
    total = 5228371513600 + extra + 9*(n*n-s*s)
    if total != 5845454495256:
        raise ArithmeticError((parts,total))
    print("16640 panels including split merges", parts, "total", total)


if __name__ == "__main__":
    check()
