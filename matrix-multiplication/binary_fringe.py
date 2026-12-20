"""Exact binary fringe costs for real and complex multiplication through 227.

See binary-fringe.md. Run with --table to emit every price and witness.
No numerical libraries, dense target matrices or timing assumptions.
"""
import argparse
from array import array
from fractions import Fraction
from functools import cache
from itertools import product

from binary_orientation import directions
from cartesian_transfer import gauss, options
from origin_prices import build, menus
from path_prices import endpoints
from transported import Tape, coefficients, factor
from weighted_cover import Prices, rim_minimum


LIMIT = 227
DEPTH = 5


def corrections():
    """Check local face pairings and all the shared inverse transforms."""
    # External coordinates in row-major order. In each slot, fix one
    # index and put the inverse transpose on the opposite fringe vector.
    for slot,(order,pivot,sign) in enumerate((((0,1,3,2),1,-1),
                                               ((0,3,1,2),0,1),
                                               ((0,1,2,3),0,-1))):
        t = Tape(4)
        outside,_ = factor(slot,t)
        t.outputs = tuple(outside[u] for u in order)
        for index in range(2):
            active = index == (1,0,1)[slot]
            positions = (index,index+2) if slot==2 else (2*index,2*index+1)
            for coord,j in product(range(4),range(2)):
                v = [int(i==coord) for i in range(4)]
                x = t.apply(v)
                y = [int(i==j) for i in range(2)]
                if active:
                    y[pivot] += sign*y[1-pivot]
                if sum(x[k]*z for k,z in zip(positions,y)) != v[positions[j]]:
                    raise ArithmeticError(("local fringe pairing",slot,coord,j))

        # Start with all raw coordinates. Each processed bit adds a
        # single third local form to each pair sharing the other factors.
        forms = {(): (1,)}
        for j in range(1,DEPTH+1):
            old = forms
            forms = {}
            for label,row in old.items():
                zero = (0,)*len(row)
                forms[(0,)+label] = row+zero
                forms[(1,)+label] = zero+row
                a,b = (1,sign) if pivot==0 else (sign,1)
                forms[(2,)+label] = tuple(c*x for c in (a,b) for x in row)
            if len(set(forms.values())) != 3**j:
                raise ArithmeticError("non-distinct fringe forms")
            for label,row in forms.items():
                if 2 in label:
                    i = label.index(2)
                    u,v = [forms[label[:i]+(x,)+label[i+1:]] for x in (pivot,1-pivot)]
                    if row != tuple(a+sign*b for a,b in zip(u,v)):
                        raise ArithmeticError("fringe gate")


def direct(n):
    return (2*n-1)*n*n


def fringes(n):
    """Leading side n=m*t with a smaller leading square s in each block."""
    for i in range(DEPTH+1):
        m = 2**i
        if n%m:
            continue
        t = n//m
        for j in range(1,DEPTH+1):
            for k in range(1,t//2**j+1):
                s = 2**j*k
                h = t-s
                outer = 3*(i*n*n+j*(m*s)**2)//4
                inside = 4*(7**j-4**j)*k*k+7**j*direct(k)
                extra = direct(t)-direct(s)+3*(3**j-2**j)*k*h
                inner = 4*(7**i-4**i)*t*t+7**i*(inside+extra)
                yield outer+inner, 2*outer+5*n*n+3*inner, f"face/{i}/{j}/{k}/{h}"


@cache
def thresholds(j):
    """Minimum row, minimum column and minimum maximum on each support."""
    if j==0:
        return (((0,0,0),)*3,)
    m = 2**(j-1)

    def extend(high,low):
        u,v,h = low
        return (m*min(a for a,b in high)+u, m*min(b for a,b in high)+v,
                min(m*a+h if a==b else m+(u if a else v) for a,b in high))

    out = []
    for case in zip(*(directions(t,0) for t in range(3)),strict=True):
        high = [tuple(divmod(i,2) for i,x in enumerate(row) if x) for row in case]
        for low in thresholds(j-1):
            out.append(tuple(extend(a,b) for a,b in zip(high,low)))
    return tuple(out)


@cache
def histogram(j):
    """How many words use one, two or three last-layer positions?"""
    hist = [[0]*2**j for _ in range(3)]
    for (a,b,c),(d,e,f),(g,h,l) in thresholds(j):
        x,y,z = max(a,g),max(b,d),max(e,h)
        for u in (x,y,z):
            hist[0][u] += 1
        for u in (max(x,y,c),max(y,z,f),max(x,z,l)):
            hist[1][u] += 1
        hist[2][max(c,f,l)] += 1
    if [sum(row) for row in hist]!=[3*7**j,3*7**j,7**j]:
        raise ArithmeticError("threshold count")
    return hist


def crop(n,j,w):
    """Pay every padded forward map and drop zero trilinear terms only."""
    m = 2**j
    k,v = divmod(n-1,m)
    products = 7**j*k**3+sum(sum(row[:v+1])*k**(2-i)
                             for i,row in enumerate(histogram(j)))
    side = m*(k+1)
    outer = 3*j*side**2//4
    inner = 3*(7**j-m*m)*(k+1)**2
    if w==1:
        return 2*products+outer+inner-n*n
    return 6*products+2*outer+4*side**2+3*inner-2*n*n


def crop_support():
    """Independently enumerate the supports of all words through depth three."""
    for j in range(1,4):
        for word,triplet in zip(product(range(7),repeat=j),thresholds(j),strict=True):
            for slot,bounds in enumerate(triplet):
                pairs = [(0,0)]
                for code in word:
                    pairs = [(2*a+u//2,2*b+u%2) for a,b in pairs
                             for u,z in enumerate(directions(slot,0)[code]) if z]
                if bounds!=(min(a for a,b in pairs),min(b for a,b in pairs),
                            min(max(a,b) for a,b in pairs)):
                    raise ArithmeticError(("cropped support",word,slot))


def brute(table,n):
    """Unpruned independent comparison of all eligible core and tile sizes."""
    f,w = table.value,table.width
    best = f[n]
    for s in range(n-n//8,n):
        if f[s]>=best:
            continue
        for b in range(1,n+1):
            whole = (n+b-1)//b
            core = (s+b-1)//b
            short = (n-s+b-1)//b
            count = short*(whole**2+whole*core+core**2)
            sums = count-whole**2-short*(whole+core)
            best = min(best,f[s]+count*f[b]+w*(n*n+sums*b*b))
    return best


def compare():
    before,_,after = menus()
    controls = endpoints(build(before,LIMIT))
    previous = endpoints(build(after,LIMIT))
    for field,w,control,base in zip(("real","complex"),(1,2),controls,previous):
        origin = [(0,"empty")]
        faces = [(0,"empty")]
        combined = [(0,"empty")]
        for n in range(1,LIMIT+1):
            best = (base.value[n],"origin")
            if w==2:
                best = min(best,*options(n,previous[0].value))
            origin.append(best)
            faces.append(min([best]+[(row[w-1],row[2]) for row in fringes(n)]))
            combined.append(min([faces[-1]]+[(crop(n,j,w),f"crop/{j}")
                            for j in range(1,DEPTH+1)]))
        tabs = [control]+[Prices(w,array("Q",(v for v,_ in choices)),None)
                          for choices in (origin,faces,combined)]
        for n in range(1,LIMIT+1):
            data = [rim_minimum(tab,n) for tab in tabs]
            old,prior,face,new = (row[0] for row in data)
            if not old>=prior>=face>=new>0:
                raise ArithmeticError(("nested prices",field,n))
            if n in (25,26,50,63,77,128,137,152,191,227):
                if any(row[0]!=brute(tab,n) for row,tab in zip(data,tabs)):
                    raise ArithmeticError(("independent border",field,n))
            _,s,b = data[-1]
            yield field,n,old,prior,face,new,s,b,combined[s][1],combined[b][1]


def verify(emit):
    gauss()
    coefficients()
    corrections()
    crop_support()
    counts = {}
    for row in compare():
        field,n,old,prior,face,new = row[:6]
        tally = counts.setdefault(field,[0]*8)
        gap = Fraction(old-new,old)
        bits = (old==prior,old==prior and face<old,old==prior and new<old,
                face<prior,new<prior,new<old,gap>=Fraction(1,100),new<old and n%2==1)
        for i,condition in enumerate(bits):
            tally[i] += condition
        if emit:
            print(*row,sep="\t")
    if (counts["real"]!=[182,98,121,119,143,166,98,83]
            or counts["complex"]!=[11,0,0,92,110,216,110,108]):
        raise ArithmeticError(("changed comparison",counts))
    print("ties before, broken by faces, broken by either, improved by faces,"
          " improved by either, total wins, at least 1%, odd wins")
    for field,values in counts.items():
        print(field,*values)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table",action="store_true")
    verify(parser.parse_args().table)
