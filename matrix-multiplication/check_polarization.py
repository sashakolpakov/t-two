"""Exact signed path fixtures for interleaved.paired.

Start at the wires just before the common internal binary expansions.
Compare the direct trace and every coefficient of its boundary test
with the mixed circuit. Count both circuits from the expanded inputs.
Run with python3 -B -S check_polarization.py.
"""
from itertools import product
from random import Random

from cropped_maps import transforms
from interleaved import paired


class Gates:
    def __init__(self):
        self.linear = self.products = 0

    def add(self, x, y):
        self.linear += 1
        return x+y

    def mul(self, x, y):
        self.products += 1
        return x*y

    def total(self, terms):
        it = iter(terms)
        value = next(it)
        for term in it:
            value = self.add(value,term)
        return value


def axis(data, stride, width, operation):
    """Act on one digit of a flat tensor, preserving the other digits."""
    out = []
    for start in range(0,len(data),stride*width):
        columns = [data[start+j*stride:start+(j+1)*stride] for j in range(width)]
        rows = (operation(*args) for args in zip(*columns,strict=True))
        for entries in zip(*rows,strict=True):
            out.extend(entries)
    return out


def expand(data, size, j, w, slot):
    _,inner = transforms(slot)
    for i in reversed(range(j)):
        data = axis(data,size*w*4**i,4,inner)
    if w==2:
        def encoded(x,y):
            return (x+y,-x,-y) if slot==2 else (x,-y,y-x)
        data = axis(data,size,2,encoded)
    return data


def pull(data, size, j, w, gates):
    """Transpose the encoded and internal binary test maps, in reverse order."""
    add = gates.add
    if w==2:
        data = axis(data,size,3,lambda p,q,r: (add(p,-q),add(p,-r)))

    def binary(a,b,c,d,e,f,g):
        t = add(add(a,f),g)
        return add(a,b),add(c,-g),add(t,-d),add(t,e)

    for i in range(j):
        data = axis(data,size*w*4**i,7,binary)
    return data


# Four successive terms share the left, middle and test wires with signs
# (-,+,-) in rotation zero. Absolute labels 1,2,3 name the three groups.
PATH = ((-1,1,2,3),(1,2,2,3),(1,2,-3,3))


def address(rotations, terms, slot):
    group,sign = 0,1
    for rot,t in zip(rotations,terms,strict=True):
        wire = PATH[(slot+rot)%3][t]
        group = 3*group+abs(wire)-1
        if wire<0:
            sign = -sign
    return group,sign


def incidence(values, size, rotations, slot, gates):
    """Apply one path digit at a time. Pure products lose their input sign."""
    for i,rot in enumerate(reversed(rotations)):
        source = PATH[(slot+rot)%3]
        test = PATH[(2+rot)%3]

        def route(*xyz):
            result = [None]*3
            for a,b in zip(source,test,strict=True):
                x = xyz[abs(a)-1]
                if b<0:
                    x = -x
                index = abs(b)-1
                old = result[index]
                result[index] = x if old is None else gates.add(old,x)
            return result

        values = axis(values,size*3**i,3,route)
    return values


def fixture(v, rotations, j, w):
    k = len(rotations)
    groups = 3**k
    s,m = w*4**j,(1 if w==1 else 3)*7**j
    rng = Random(1709+v+13*j+23*w+31*k)
    raw = [[rng.randrange(-4,5) for _ in range(groups*s*v*v)] for _ in range(3)]
    left,right,test = (expand(data,v*v,j,w,slot) for slot,data in enumerate(raw))
    direct,mixed = Gates(),Gates()
    rows,cols = [],[]
    # One pure product sum per group, expanded channel and row or column.
    for base in range(0,len(left),v*v):
        for i in range(v):
            rows.append(mixed.total(mixed.mul(left[base+i*v+h],left[base+i*v+h+1])
                                    for h in range(0,v-1,2)))
            cols.append(mixed.total(mixed.mul(right[base+h*v+i],right[base+(h+1)*v+i])
                                    for h in range(0,v-1,2)))

    expected,main = [None]*len(test),[None]*len(test)
    for terms in product(range(4),repeat=k):
        (a,sa),(b,sb),(z,sz) = (address(rotations,terms,slot) for slot in range(3))
        for channel in range(m):
            for i,l in product(range(v),repeat=2):
                ia = (a*m+channel)*v*v+i*v
                ib = (b*m+channel)*v*v+l
                out = (z*m+channel)*v*v+i*v+l
                ref = direct.total(direct.mul(sa*left[ia+h],sb*right[ib+h*v])
                                   for h in range(v))
                terms_here = []
                for h in range(0,v-1,2):
                    x = mixed.add(sa*left[ia+h],sb*right[ib+(h+1)*v])
                    y = mixed.add(sa*left[ia+h+1],sb*right[ib+h*v])
                    terms_here.append(mixed.mul(x,y))
                if v%2:
                    terms_here.append(mixed.mul(sa*left[ia+v-1],sb*right[ib+(v-1)*v]))
                value = mixed.total(terms_here)
                if expected[out] is None:
                    expected[out],main[out] = sz*ref,sz*value
                else:
                    expected[out] = direct.add(expected[out],sz*ref)
                    main[out] = mixed.add(main[out],sz*value)

    trace = sum(x*y for x,y in zip(expected,test,strict=True))
    goal = pull(expected,v*v,j,w,direct)
    got = pull(main,v*v,j,w,mixed)
    rows = incidence(pull(rows,v,j,w,mixed),s*v,rotations,0,mixed)
    cols = incidence(pull(cols,v,j,w,mixed),s*v,rotations,1,mixed)
    for channel in range(groups*s):
        for i,l in product(range(v),repeat=2):
            index = (channel*v+i)*v+l
            t = mixed.add(got[index],-rows[channel*v+i])
            got[index] = mixed.add(t,-cols[channel*v+l])

    if got!=goal or trace!=sum(x*y for x,y in zip(got,raw[2],strict=True)):
        raise ArithmeticError(("contraction",v,rotations,j,w))
    delta = mixed.linear-direct.linear,direct.products-mixed.products
    if direct.products!=4**k*m*v**3 or delta!=paired(v,k,j,w):
        raise ArithmeticError(("gate counts",v,rotations,j,w,delta))
    return delta


def check():
    count = 0
    for k in range(3):
        for rotations in product(range(3),repeat=k):
            for v,j,w in ((2,0,1),(3,1,2)):
                fixture(v,rotations,j,w)
                count += 1
    fixture(4,(2,0),2,1)
    h,z = fixture(5,(1,2),2,2)
    print("Signed path fixtures",count+2)
    print("Encoded v=5 k=2 j=2 extra linear",h,"saved products",z)


if __name__=="__main__":
    check()
