"""Direct float64 reference for one or two signed LITA paths on side-four leaves."""
from functools import cache
from itertools import product
from math import comb, prod

import numpy as np


def _axes(rotations):
    axes = tuple(rotations)
    if len(axes) not in (1,2) or any(r not in range(3) for r in axes):
        raise ValueError("expected one or two rotations in {0,1,2}")
    return axes


@cache
def _directions():
    """Read the signed factors of all full paths at base 10, in both gauges."""
    from shear_potential import axis

    data = {}
    for pin,slot in product((0,1),range(3)):
        wires = axis(10,slot,pin).outputs
        start = 16*comb(6,3)+6*pin  # skip triangles and the shortened direction
        for i,r in product(range(5*4-pin),range(3)):
            h = (r+1)%3
            ids = (r,3+r,9+h,6+h)
            labels = {}
            path = []
            for offset in ids:
                w = wires[start+12*i+offset]
                group = labels.setdefault(abs(w),len(labels))
                path.append((group,1 if w>0 else -1))
            if len(labels)!=3 or data.setdefault((slot,r),path)!=path:
                raise ArithmeticError("inconsistent signed path")
    return data


def inputs(n,rotations,seed,integer):
    """Independent float32 operands in sample, group, coordinate, row, column order."""
    shape = (n,3**len(_axes(rotations)),2,4,4)
    rng = np.random.default_rng(seed)

    def draw():
        if integer:
            return rng.integers(-4,5,size=shape,dtype=np.int32).astype(np.float32)
        return rng.standard_normal(shape,dtype=np.float32)
    return draw(),draw()


def _terms(rotations):
    wires = _directions()
    for word in product(range(4),repeat=len(rotations)):
        groups = []
        sign = 1
        for slot in range(3):
            group = 0
            for r,t in zip(rotations,word):
                index,s = wires[slot,r][t]
                group = 3*group+index
                sign *= s
            groups.append(group)
        yield *groups,sign


def reference(a,b,rotations):
    """Use four ordinary products in the basis (1,zeta), with zeta²=-1-zeta."""
    axes = _axes(rotations)
    if a.shape!=b.shape or a.shape[1:]!=(3**len(axes),2,4,4):
        raise ValueError("incompatible path operands")
    result = np.zeros(a.shape,dtype=np.float64)
    terms = tuple(_terms(axes))

    def mm(x,y):
        # Use the single contraction loop, without a BLAS call.
        return np.einsum("nik,nkj->nij",x,y,optimize=False)

    for start in range(0,len(a),512):
        slab = slice(start,start+512)
        x,y = a[slab].astype(np.float64),b[slab].astype(np.float64)
        out = result[slab]
        for i,h,l,sign in terms:
            u,v = x[:,i,0],x[:,i,1]
            c,d = y[:,h,0],y[:,h,1]
            vd = mm(v,d)
            out[:,l,0] += sign*(mm(u,c)-vd)
            out[:,l,1] += sign*(mm(u,d)+mm(v,c)-vd)
    return result


def check():
    """Compare the wire-derived oracle with the three-product signed convention."""
    from check_polarization import address

    count = 0
    for k in (1,2):
        for rotations in product(range(3),repeat=k):
            for integer in (True,False):
                a,b = inputs(2,rotations,37+count,integer)
                expected = np.zeros(a.shape,dtype=np.float64)
                for word in product(range(4),repeat=k):
                    paths = [address(rotations,word,s) for s in range(3)]
                    (i,_),(h,_),(l,_) = paths
                    sign = prod(s for _,s in paths)
                    for sample in range(2):
                        x,y = a[sample,i].astype(np.float64)
                        c,d = b[sample,h].astype(np.float64)
                        p = x@c
                        expected[sample,l,0] += sign*(p-y@d)
                        expected[sample,l,1] += sign*(p-(x-y)@(c-d))
                out = reference(a,b,rotations)
                tol = 0 if integer else 1e-12
                np.testing.assert_allclose(out,expected,atol=tol,rtol=0)
                count += 1
    print("Checked",count,"two-sample cases across all rotations")


if __name__=="__main__":
    check()
