"""Cross-check the documented grid charges against the exported plans.

Use --log PATH to compare a fresh cycle_prices.py --report run row by row.
"""
import argparse
import csv
from pathlib import Path

import cycle_eight
import cycle_projection
import cycle_shift
from cycle_prices import BANDS, SAMPLES, TIES, target
from five_triples import MAPS
from marked_grid import hybrid, special


def check(log=None):
    path = Path(__file__).with_name("cycle-samples.tsv")
    with path.open() as f:
        data = list(csv.reader(f, delimiter="\t"))[1:]
    fields = ("real", "complex")
    if [(r[0], int(r[1])) for r in data] != [(f,n) for f in fields for n in SAMPLES]:
        raise ArithmeticError("missing, extra or out-of-order cases")
    if log:
        actual = []
        for text in Path(log).read_text().splitlines():
            if text.startswith("sample\t"):
                _, w, *row = text.split("\t")
                actual.append([fields[int(w)-1], *row])
        if actual != data:
            raise ArithmeticError("plans or charges do not match this run")
    bills = {}
    for field, order, old, control, price, total, extra, _, _ in data:
        n,x,y,z = map(int, (order,old,control,price))
        w = fields.index(field)+1
        if not x >= y >= z > 0 or total != f"{(x-z)/x:.6%}" or extra != f"{(y-z)/y:.6%}":
            raise ArithmeticError(("comparison",field,n))
        bp = max((p for start,p in BANDS[w] if n >= start), default=0)
        if n >= 1536 and n % 128 == 0:
            if n in TIES[w]:
                if x != z:
                    raise ArithmeticError(("tie",field,n))
            else:
                bp = max(bp, target(n,w))
        if 10000*(x-z) < bp*x:
            raise ArithmeticError(("margin",field,n))
        bills[field,n] = z
    print(len(data), "sample prices, percentages and guarantees verified")

    # Reassemble the selected grids without the endpoint search or group recurrence.
    q,r,l,m,z = cycle_projection.cost(25,1,10)
    if q*3 != 3690 or 45*r+9*(l+m+z) != bills["real",3686]:
        raise ArithmeticError("restricted shifted cycle")
    q,r,l,m,z = hybrid(10)
    three = 3*r*400+32*(3*(l+m+z)-l+r)
    u,a,b,c = cycle_eight.cost(18)
    last = u*1332+72*(a+b+c)
    if q*4 != 2*18**2*6 or three != 4221894723904 or last != 100805859828:
        raise ArithmeticError("hybrid and single cycles")
    for n in (15514,15552):
        if three+6*last+676*((n+3)//4)**2+9*n*n != bills["complex",n]:
            raise ArithmeticError(("hybrid core", n))

    n, v = 25205, 5041
    q,r,l,m,z = special(14,9,1)
    unit = r*2107+98*(l+m+z)
    u,a,b,c = cycle_shift.cost(19)
    single = u*2107+98*(a+b+c)
    if min(7*q,7*2*19**2) < v or 5*v != n:
        raise ArithmeticError("order-five capacity")
    combined = 6*unit-98*(l-r)+9*single+2*MAPS*v*v+9*n*n
    if unit != 2730256635281 or single != 209171742528 or combined != bills["complex",n]:
        raise ArithmeticError("aligned order-five tensor")
    print("Reconstructed 3686, 15514, 15552 and 25205 from individual charges")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log")
    check(parser.parse_args().log)
