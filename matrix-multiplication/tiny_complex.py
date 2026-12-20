"""Directional lower bounds for the two families in tiny-complex.md."""
import csv
from collections import Counter
from itertools import product
from pathlib import Path

from binary_orientation import directions


def changes():
    """Pairs of basis and inverse transpose, modulo two."""
    for a,b,c,d in product(range(2),repeat=4):
        if (a*d+b*c)%2:
            yield (a,b,c,d),(d,c,b,a)


def transform(slot,left,right):
    """Flatten left^T * F * right in row-major order."""
    for f in directions(slot,0):
        yield tuple(sum(left[2*i+a]*right[2*j+b]*f[2*i+j]
                        for i,j in product(range(2),repeat=2))%2
                    for a,b in product(range(2),repeat=2))


def project(row,a,b):
    """A last layer has label zero only on the corresponding index."""
    return tuple(x if not ((a and i//2) or (b and i%2)) else 0
                 for i,x in enumerate(row))


def surviving(words,a,b,c):
    for u,v,z in words:
        row = project(u,a,b),project(v,b,c),project(z,a,c)
        if all(map(any,row)):
            yield row


def check_orientation(words):
    for slot in zip(*words,strict=True):
        if len(set(slot))!=7 or not all(map(any,slot)):
            raise ArithmeticError("interior directions")
    raw = [sum(sum(row)==1 for row in word) for word in words]
    key = sum(raw),raw.count(3)
    if 2*key[0]-key[1]>17:
        raise ArithmeticError("too many raw scalar directions")

    for bits in product(range(2),repeat=3):
        count = sum(1 for _ in surviving(words,*bits))
        if count<(7,4,2,1)[sum(bits)]:
            raise ArithmeticError(("short support",bits,count))
    for slot in range(3):
        for a,b in ((1,0),(0,1),(1,1)):
            # Opposite index is in a full layer.
            bits = ((a,b,0),(0,a,b),(a,0,b))[slot]
            seen = {w[slot] for w in surviving(words,*bits)}
            if sorted(map(sum,seen))!=([1] if a and b else [1,1,2]):
                raise ArithmeticError(("fringe directions",slot,bits))
    return key


def binary_bound(n):
    """One binary layer, including the conservative rank-mixing penalty."""
    k,h = divmod(n,2)
    if k<1:
        raise ValueError("the binary family starts at order two")
    terms = 7*k**3+h*(12*k*k+6*k+1)
    forward = 46*k*k+h*(30*k+3)
    return 6*terms+forward-2*n*n-(14 if k==1 else 0)


def check():
    tally = Counter()
    for (p,dual_p),(q,dual_q),(r,dual_r) in product(changes(),repeat=3):
        # The binary test is indexed by (row,column), not trace order.
        words = tuple(zip(transform(0,p,q),transform(1,dual_q,r),
                          transform(2,dual_p,dual_r),strict=True))
        tally[check_orientation(words)] += 1
    if tally!={(6,0):24,(8,0):144,(9,1):48}:
        raise ArithmeticError(tally)
    print("Index-basis patterns",sorted(tally.items()))
    with Path(__file__).with_name("practical-orders.tsv").open() as src:
        rows = {int(row["order"]):row for row in csv.DictReader(src,delimiter="\t")
                if row["field"]=="complex" and int(row["order"])<=11}
    print("order  control  shared scalar floor  binary floor")
    for n in range(1,12):
        r = rows[n]
        # All triples of rank three, or all of rank four.
        scalar = min((6*n+2)*n*n,(8*n-2)*n*n)
        binary = binary_bound(n) if n>=2 else None
        k,h = divmod(n,2)
        if (scalar!=int(r["control"]) or scalar!=int(r["revised"])
                or (binary is not None and (binary<scalar or
                    binary-scalar!=6*k*k*(5-k)+h*(14*k-1)-(14 if k==1 else 0)))):
            raise ArithmeticError(("small order",n,scalar,binary))
        print(n,scalar,scalar,binary if binary is not None else "-",sep="\t")


if __name__=="__main__":
    check()
