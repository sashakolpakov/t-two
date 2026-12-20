"""Exact direction counts for the order-128 obstruction in binary-obstruction.md.

Default checks use the local binary and Hopcroft–Kerr tensors. Optionally
supply the five compressed matrices in order 4 through 8 as positional
arguments, or use --download for the pinned Lille files.
"""
import argparse
from fractions import Fraction

import binary_orientation as binary
import catalogue
import hk_maps


def direction(row):
    pivot = next(x for x in row if x)
    return tuple(Fraction(x, pivot) for x in row)


def count(terms, dims, expected):
    d, e, f = dims
    r = len(terms)
    a, b, c = [len({direction(row) for row in slot})
               for slot in zip(*terms,strict=True)]
    gap = f*a+d*b+e*c+16*r-19*d*e*f
    if (r,a,b,c,gap)!=expected or gap<0:
        raise ArithmeticError((dims,r,a,b,c,gap))
    print(dims, "terms",r,"distinct",a,b,c,"excess numerator",gap)
    return gap


def unpack(indices, dim):
    return tuple(int(i in indices)-int(-i in indices) for i in range(1,dim+1))


def check(files=()):
    binary.local()
    terms = list(zip(*(binary.directions(slot,0) for slot in range(3)), strict=True))
    gap = count(terms,(2,2,2),(7,7,7,7,2))
    hk_maps.verify()
    rect = [tuple(unpack(row,m) for row,m in zip(t,(6,6,9),strict=True)) for t in hk_maps.HK]
    count(rect,(3,2,3),(15,15,15,15,18))
    if files:
        counts = [(48,128),(90,463),(145,954),(237,2444),(336,3712)]
        for n,(lines,delta),src in zip(range(4,9),counts,files,strict=True):
            terms = catalogue.load_scheme(n,src)
            catalogue.verify(n,terms)
            count(terms,(n,n,n),(len(terms),lines,lines,lines,delta))

    # Every subset size of parents with one complete extra binary level.
    parents = 7**4
    cost = parents*(3*64+2*512)-128**2
    if cost!=2903232 or gap*4**3!=16*8:
        raise ArithmeticError("baseline or full split")
    for m in range(parents+1):
        per_slot = (parents-m)*64 + m*7*16
        rank = (parents-m)*512 + m*7*64
        if 3*per_slot+2*rank-128**2 != cost+16*m:
            raise ArithmeticError(("parent subset size",m))
    print("Base",cost,"and all",parents+1,"subset sizes checked.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*")
    parser.add_argument("--download",action="store_true")
    args = parser.parse_args()
    if len(args.files) not in (0,5) or (args.download and args.files):
        parser.error("Supply five archives in increasing order, --download, or neither.")
    check([None]*5 if args.download else args.files)
