"""Every finite product premium, using explicit replacements in the control.

A bill is (C,R) with total arithmetic C and real variable products R.
Discard a control plan only if a replacement uses at most R products
and saves at least n^2/32 in C. See finite-prices.md for induction.
"""
from functools import cache

import binary_fringe as fringe
import cartesian_transfer
import closing_sums
import hk_gauge
import mixed_binary
from batch_only import BASES
from path_prices import steps
from practical_orders import revised
from section_total import ceil

REAL, CARTESIAN, ENCODED = 1, 2, 3
LIMIT = 208


def branches():
    # Only the original 179 steps matter here. Pinned origins suffice.
    old = steps(closing=True,gauge=True)
    new = revised()[:len(old)]
    remaining = set()
    for (d,r,a,e,q,z),row,(_,_,_,base,j) in zip(old,new,BASES,strict=True):
        D,R,A,E,Q,Z = row
        if (d,r,e,q,z)!=(D,R,E,Q,Z) or d!=base*2**j:
            raise ArithmeticError("changed product or path count")
        if base>=10 and a-A!=4**j*closing_sums.saving(base):
            raise ArithmeticError("pinned LITA")
        if a==A:
            if e or z:
                raise ArithmeticError("an unchanged step with paths")
            remaining.add((d,r,a))
        elif 32*(a-A)<d*d:
            raise ArithmeticError(("insufficient reduction",row))
    if len(old)!=179 or remaining!={(2,7,15),(4,49,156)}:
        raise ArithmeticError(("unhandled steps",remaining))
    if (hk_gauge.INPUTS,hk_gauge.OUTPUT)!=(20,22):
        raise ArithmeticError("rectangular gauge")
    return sorted(remaining)


@cache
def alternatives(n,mode):
    """A small set of concrete offers, independent of the control price."""
    out = []
    for j in range(1,5):
        k = ceil(n,2**j)
        s = 2**j*k
        products = 7**j*k**3
        external = 3*j*s*s//4
        inner = 4*(7**j-4**j)*k*k + 7**j*fringe.direct(k)
        if mode==REAL:
            # Use the mixed circuit for the real offers. Complex offers
            # use the uniform circuit with its explicit external split.
            discount = 2*4**(j-3)*k*k if j>=3 else 0
            out.append((external+inner-discount,products))
        else:
            extra = 5 if mode==CARTESIAN else 4
            out.append((2*external+extra*s*s+3*inner,3*products))
    if mode!=ENCODED:
        for a,b,name in fringe.fringes(n):
            i,j,k,h = map(int,name.split("/")[1:])
            if (i,j) not in ((0,1),(0,2),(1,1),(2,1)):
                continue
            s = 2**j*k
            rank = 7**i*(7**j*k**3+(s+h)**3-s**3)
            out.append((a,rank) if mode==REAL else (b,3*rank))
    if mode==REAL and n==47:
        # A side-46 witness with one classical row and column.
        cost = fringe.direct(47)-fringe.direct(46)
        count = 47**3-46**3
        out.extend((a+cost,b+count) for a,b in alternatives(46,REAL))
    return tuple(out)


def replaced(n,mode,c,r):
    return any(32*(c-cost)>=n*n and rank<=r for cost,rank in alternatives(n,mode))


@cache
def residual(n,mode):
    """List bills still needing attention, ignoring multiplicity of equal bills."""
    candidates = set()
    w = 1 if mode==REAL else 2
    if n<=13 and mode!=ENCODED:
        candidates.add((w*(2*w*n-1)*n*n,w*w*n**3))
    if mode!=REAL:
        extra = 5 if mode==CARTESIAN else 4
        candidates.update((3*c+extra*n*n,3*r) for c,r in residual(n,REAL))
    if n>1:
        for d,m,a in ((2,7,15),(4,49,156)):
            v = ceil(n,d)
            candidates.update((m*c+w*a*v*v,m*r) for c,r in residual(v,mode))
    return tuple(sorted((c,r) for c,r in candidates if not replaced(n,mode,c,r)))


@cache
def exterior(n,w):
    if w==REAL:
        return residual(n,REAL)
    public = set(residual(n,CARTESIAN))
    public.update((c+9*n*n,r) for c,r in residual(n,ENCODED))
    return tuple(sorted((c,r) for c,r in public if not replaced(n,CARTESIAN,c,r)))


def borders(w,last,start):
    tested = 0
    for n in range(start,8*last//7+1):
        if exterior(n,w):
            raise ArithmeticError(("uncovered core",w,n))
        for s in range(n-n//8,n):
            for c,r in exterior(s,w):
                for b in range(1,n+1):
                    x,y,z = ceil(n,b),ceil(s,b),ceil(n-s,b)
                    calls = z*(x*x+x*y+y*y)
                    merges = calls-x*x-z*(x+y)
                    for a,p in exterior(b,w):
                        cost = c+calls*a+w*(n*n+merges*b*b)
                        rank = r+calls*p
                        if not replaced(n,w,cost,rank):
                            raise ArithmeticError(("border",w,n,s,b,cost,rank))
                        tested += 1
    return tested


def check():
    mixed_binary.local()
    tapes = [mixed_binary.encoder(s) for s in range(3)]
    for s,t in enumerate(tapes):
        mixed_binary.verify(s,t)
    mixed_binary.contraction(tapes)
    hk_gauge.verify()
    fringe.corrections()
    cartesian_transfer.gauss()
    print("Unchanged square rules",branches())
    for mode,expected in ((REAL,(23,44)),(CARTESIAN,(11,11)),(ENCODED,(38,52))):
        words = [n for n in range(1,LIMIT+1) if residual(n,mode)]
        if not words or max(words)>LIMIT//4 or (len(words),max(words))!=expected:
            raise ArithmeticError(("induction not closed",mode,words))
        print("Mode",mode,"residual sides",len(words),"last",max(words))
    for w,last,start in ((REAL,44,46),(CARTESIAN,11,12)):
        active = [n for n in range(1,LIMIT+1) if exterior(n,w)]
        if max(active)!=last:
            raise ArithmeticError(("exterior coverage",w,active))
        tested = borders(w,last,start)
        if tested != (170 if w==REAL else 16):
            raise ArithmeticError(("residual borders",w,tested))
        print("Width",w,"last residual core",last,"border bills",tested)


if __name__=="__main__":
    check()
