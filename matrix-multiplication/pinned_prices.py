"""Prove a 2 w n^2 core saving with at most the old number of products.

The pairs used for dominance are (products, total operations). Prices
never enter the finite check. See pinned-prices.md for the induction.
"""
from math import inf

import closing_sums
import edge_shift
import fixed_origin
import hk_maps
import origin_prices
from batch_only import BASES
from practical_orders import revised
from section_total import ceil


REAL, CARTESIAN, ENCODED = range(3)
LAST = (224,128,128)
LIMIT = 32*max(LAST)


def sheared():
    """The first 179 entries keep all ranks. The next 140 allow six extra terms."""
    menu = list(revised())
    pos = len(BASES)
    for i,(_,_,_,base,j) in enumerate(BASES):
        if base<10:
            continue
        pin = fixed_origin.saving(base)-closing_sums.saving(base)
        for key,gain in ((i,pin),(pos,edge_shift.saving(base))):
            d,r,a,e,q,z = menu[key]
            if d!=base*2**j or q!=7**j:
                raise ArithmeticError("transport index")
            menu[key] = d,r,a-4**j*gain,e,q,z
        pos += 1
    if pos!=len(menu) or pos!=319:
        raise ArithmeticError("incomplete step list")
    return tuple(menu)


def steps():
    rows = sheared()[:179]
    pure = set()
    for old,new,(_,_,_,base,j) in zip(origin_prices.PRIOR,rows,BASES,strict=True):
        d,r,a,e,q,z = old
        if old[:2]!=new[:2] or old[3:]!=new[3:] or d!=base*2**j:
            raise ArithmeticError("changed rank, paths or multiplicities")
        if base>=10 and a-new[2]!=4**j*fixed_origin.saving(base):
            raise ArithmeticError("pinned gate count")
        if base>2:
            if a-new[2]<2*d*d:
                raise ArithmeticError(("insufficient saving",old))
        elif e or z or r<d*d:
            raise ArithmeticError("binary branch")
        else:
            pure.add((d,r,a))
    if sorted(pure)!=[(2,7,15),(4,49,156),(8,343,1260),
                      (16,2401,9348),(32,16807,66972)]:
        raise ArithmeticError("unexpected binary rules")
    if (hk_maps.INPUTS,hk_maps.OUTPUT)!=(22,21):
        raise ArithmeticError("rectangular control")
    return rows,sorted(pure)


def frontier(pairs):
    """Keep one representative with no higher charges in either coordinate."""
    best = inf
    for r,c in sorted(pairs):
        if c<best:
            yield r,c
            best = c


def offers(rows,n,mode):
    """One pinned step with classical real leaves, sharing all paths."""
    for d,r,a,e,q,z in rows:
        v = ceil(n,d)
        t = e*q
        direct = (2*v-1)*v*v
        products = r*v**3
        real = r*direct+(a-z+t)*v*v
        if mode==REAL:
            yield products,real
        else:
            ell = 5 if mode==CARTESIAN else 4
            yield 3*products,3*real+ell*n*n
            leaf = 3*direct+ell*v*v
            joint = (r-4*t)*leaf+t*(3*leaf+6*v**3)+2*(a-z)*v*v
            yield 3*products,joint


def unresolved(n,mode,real,prior,pure):
    w = 1 if mode==REAL else 2
    if n<=21 and mode!=ENCODED:
        yield w*w*n**3,w*(2*w*n-1)*n*n
    if mode!=REAL:
        ell = 5 if mode==CARTESIAN else 4
        for r,c in real[n]:
            yield 3*r,3*c+ell*n*n
    if n>1:
        for d,r,a in pure:
            v = ceil(n,d)
            for p,c in prior[v]:
                yield r*p,r*c+w*a*v*v
        x,y,h = ceil(n,3),ceil(n,2),ceil(n,6)
        for p,c in prior[x]:
            for q,b in prior[h]:
                yield 15*(p+4*q),15*(c+4*b)+w*(22*x*y+36*x*x)


def borders(rows,all_modes,w,start):
    """Test the short interval where both the core and tile can be residual."""
    def public(n):
        if w==1:
            return all_modes[REAL][n]
        return all_modes[CARTESIAN][n]+tuple(
            (r,c+9*n*n) for r,c in all_modes[ENCODED][n])
    last = LAST[0] if w==1 else max(LAST[1:])
    tested = 0
    for n in range(start,8*last//7+1):
        choices = list(frontier(offers(rows,n,w-1)))
        for s in range(n-n//8,n):
            for r,c in public(s):
                for b in range(1,n+1):
                    x,y,z = ceil(n,b),ceil(s,b),ceil(n-s,b)
                    calls = z*(x*x+x*y+y*y)
                    merges = calls-x*x-z*(x+y)
                    for j,t in public(b):
                        products = r+calls*j
                        total = c+calls*t+w*(n*n+merges*b*b)
                        if not any(p<=products and 32*(total-a)>=49*w*n*n
                                   for p,a in choices):
                            raise ArithmeticError(("border",w,n,s,b))
                        tested += 1
    print("Width",w,"border bills",tested,"from order",start)
    return tested


def check():
    rows,pure = steps()
    real = None
    all_modes = []
    for mode,expected in enumerate(((142,297,8),(91,204,7),(90,189,7))):
        w = 1 if mode==REAL else 2
        residual = [()]
        for n in range(1,LIMIT+1):
            need = 2*w*n*n
            if n>=22:
                k = n//2
                if (2*k-12)*k*k<2*n*n or (2*n-4)*n*n<4*n*n:
                    raise ArithmeticError("direct replacement")
            if n>1:
                x,h = ceil(n,3),ceil(n,6)
                if min(15*x*x,60*h*h)<n*n:
                    raise ArithmeticError("rectangular propagation")
            candidates = list(frontier(unresolved(n,mode,real,residual,pure)))
            keep = ()
            if candidates:
                choices = list(frontier(offers(rows,n,mode)))
                keep = tuple((p,c) for p,c in candidates
                             if not any(r<=p and a+need<=c for r,a in choices))
            residual.append(keep)
        active = [n for n,s in enumerate(residual) if s]
        counts = len(active),sum(map(len,residual)),max(map(len,residual))
        if counts!=expected or max(active)!=LAST[mode]:
            raise ArithmeticError((mode,counts,max(active)))
        if mode==REAL:
            real = residual
        all_modes.append(residual)
        print(("Real","Cartesian","Encoded")[mode],"residual sides, pairs, max per side",
              counts,"last",max(active))
    if LIMIT<32*max(LAST):
        raise ArithmeticError("induction")
    if borders(rows,all_modes,1,230)!=29403 or borders(rows,all_modes,2,134)!=39300:
        raise ArithmeticError("residual border coverage")
    print("Core gap 2*w*n^2. Border gap 49*w*n^2/32 from real 230 and complex 134.")


if __name__=="__main__":
    check()
