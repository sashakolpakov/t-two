"""Exact skew-part audit of Yang and Jang, Appendix A.1."""
from itertools import combinations
from pathlib import Path

import numpy as np
from check_columns import skew


def pf(c):
    a,b,c,d,e,f = map(int,c)
    return a*f-b*e+c*d


def verify():
    uv = np.loadtxt(Path(__file__).with_name("compact.txt"),dtype=int).reshape(18,2,16)
    w = np.array([np.outer(x,y)-np.outer(y,x) for x,y in uv]).reshape(18,-1)
    t = np.array([np.kron(skew(i,j),np.eye(4,dtype=int))
                  for i,j in combinations(range(4),2)]).reshape(6,-1)
    # Guess the integer coefficients, then verify every entry exactly.
    c = np.rint(np.linalg.lstsq(w.T,4*t.T,rcond=None)[0]).astype(int)
    assert np.array_equal(c.T@w,4*t)
    assert all(row.any() for row in c)
    assert all(pf(a)==0 for a in c)
    independent(w)
    i,j,k,l = np.array(list(combinations(range(16),4))).T
    a,b = np.array(list(combinations(range(18),2))).T
    v = w.reshape(18,16,16)

    def pair(i,j,k,l):
        x,y = v[:,i,j], v[:,k,l]
        return x[a]*y[b]+x[b]*y[a]

    products = pair(i,j,k,l)-pair(i,k,j,l)+pair(i,l,j,k)
    assert products.shape == (153,1820)
    independent(products)
    print("18 independent input wedges and 153 independent pairwise exterior products")
    print("All 18 output coefficients are nonzero and have rank two")


def independent(w):
    # Full rank modulo 101 certifies independence over the reals.
    m = w.copy()
    for i in range(len(m)):
        j = np.flatnonzero(m[i]%101)[0]
        m[i] = m[i]*pow(int(m[i,j]),-1,101)%101
        m[i+1:] = (m[i+1:]-m[i+1:,j,None]*m[i])%101


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify()
