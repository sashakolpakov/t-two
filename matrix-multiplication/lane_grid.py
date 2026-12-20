"""Six-label cycle with an ordered digit cut in only some point lanes.

price(t,k,h,a,b,nested) returns the side, then (real products, real operations)
for a real input pair and for a Cartesian complex input pair. See lane-grid.md.
"""
from csv import DictReader
from functools import cache
from itertools import product
from pathlib import Path

import cycle_weights
from cycle_eight import AXES, CODES, OMIT, SLOTS


@cache
def patterns(nested):
    """Collapse the six address classes. Counts depend on set sizes only."""
    coeff = {}
    stars = [sum(1 << c for c in CODES if j in OMIT[c][0]) for j in (0,1)]
    for p in product(range(6), repeat=6):
        # The three base masks know only the prescribed zeros of each slot.
        live = [sum(1 << c for c in CODES if all(p[j]!=s for j in AXES[c][s]))
                for s in SLOTS]
        if not all(live):
            continue
        def allowed(c,i):
            j,l = OMIT[c][i]
            return p[j]!=3 or (p[l]!=4 and (not nested or p[l]!=3))
        cut = [sum(1 << c for c in CODES if allowed(c,i)) for i in SLOTS]
        key = (p.count(3),p.count(4),p.count(5))
        totals = coeff.setdefault(key,[0]*20)
        for state in range(8):
            # Bit s marks a short lane of the index omitted by slot s.
            x,y,z = (cut[i] if state >> i & 1 else 255 for i in SLOTS)
            left = live[0] & y & z
            if not (left and live[1] & x & z and live[2] & x & y):
                continue
            totals[state] += 1
            if state & 1:
                continue
            # For each lane pair take the third lane full. Rotate for B,Z.
            i,j = ((left & mask).bit_count() for mask in stars)
            totals[8+state] += bool(i and j)
            for center,size in enumerate((i,j)):
                if p[center]==5 and size:
                    totals[9+state] += size-1
    return coeff


def price(t,k,h,a,b,nested=False):
    """Cut X by Y in h of k lanes. X,Y disjoint or X contained in Y."""
    y = b-a if nested else b
    u = t-1-a-y
    if min(a,b,u,k-h)<1 or y<0 or h<0:
        raise ValueError("need an unmarked symbol and a full lane")
    n = 2*(k*t*t-h*a*b)
    counts = [0]*20
    for (i,j,l),row in patterns(nested).items():
        m = a**i*y**j
        for index,value in enumerate(row):
            if value:
                projected = index>=8 and index%2
                counts[index] += value*m*u**(l-projected)

    def mult(bits,state):
        short = state.bit_count()
        return h**short*(k-h)**(bits-short)

    rank = sum(mult(3,s)*counts[s] for s in range(8))
    outputs = sum(mult(2,s)*counts[s] for s in range(0,8,2))
    joins = sum(mult(2,s)*(counts[8+s]+counts[9+s]) for s in range(0,8,2))
    z = t-1
    fibres = 4*((t+1)**4-t**4)
    transforms = ((3*z+2*(t%2))*fibres + 8*(t%2)*(t+1)**4
                  -12*z*(13+8*z+z*z))
    full = sum(cycle_weights.aliases(t,0,0))
    shared = 0 if nested else sum(cycle_weights.aliases(t,a,b))
    aliases = (k-h)**2*full+(k*k-(k-h)**2)*shared
    maps = k*k*transforms+3*joins-aliases
    real = 2*rank+maps-n*n
    cartesian = 6*rank+2*maps+4*outputs-2*n*n
    encoded = 6*rank+2*maps+3*outputs+7*n*n
    complex_cost = min(3*real+5*n*n,cartesian,encoded)
    return n,(rank,real),(3*rank,complex_cost)


CASES = (
    (16,6,1,2,12,True),
    (20,4,1,1,16,False),
    (17,6,1,7,10,True),
    (17,6,1,2,11,True),
    (17,6,1,1,14,True),
    (17,6,1,1,6,False),
    (16,7,1,4,8,True),
    (19,5,1,1,13,True),
    (19,5,1,1,5,True),
)


def check():
    for nested in (False,True):
        for t,k in ((16,6),(17,6),(19,5),(20,4)):
            n,real,_ = price(t,k,0,1,1,nested)
            d,r,l,m,o = cycle_weights.cost(t)
            if n!=k*d or real!=(k**3*r,k**2*(l+m+o+(2*k-1)*r)):
                raise ArithmeticError("uncut control")
    d,r,l,m,o = cycle_weights.cost(17,1,1)
    if 6*d!=3456 or 36*(l+m+o+11*r)!=24860002392:
        raise ArithmeticError("uniform one-pair deletion")
    rows = dict()
    for args in CASES:
        n,real,pair = price(*args)
        for field,bill in (("real",real),("complex",pair)):
            rows[n,field] = bill
    with Path(__file__).with_name("sheared-orders.tsv").open() as f:
        for row in DictReader(f,delimiter="\t"):
            n,field = int(row["order"]),row["field"]
            if (n,field) in rows:
                rank,cost = rows.pop((n,field))
                control = int(row["reoptimized"])
                print(field,n,rank,cost,control,control-cost)
    if rows:
        raise ArithmeticError("missing comparisons")


if __name__ == "__main__":
    check()
