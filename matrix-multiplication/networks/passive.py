"""Exact terminal experiment for arbitrary signed rectangular matrix products.

Run with python3 -B -S passive.py. Only the final comparison computes
AB directly. All physical edge conductances in the response are positive.
"""
from fractions import Fraction as Q
from itertools import product
import json
from random import Random

from response import laplacian, mul, schur, transpose, variation


def trial(a,b,base):
    r,k,c=len(a),len(b),len(b[0])
    assert all(len(row)==k for row in a) and all(len(row)==c for row in b)
    assert all(abs(v)<base for row in a+b for v in row)
    n=2*(r+c)
    vertices=list(range(n+k))
    sides=list(product(range(r+c),range(k),(1,-1)))
    def assemble(d,alpha,beta):
        edges=[]
        for i,h,s in sides:
            v=alpha*a[i][h] if i<r else beta*b[h][i-r]
            edges.append((2*i+(s<0),n+h,d+s*v))
        return laplacian(vertices,edges)

    def diff(j):
        return [[int(y==2*i)-int(y==2*i+1) for y in range(n)] for i in j]

    left,right=diff(range(r)),transpose(diff(range(r,r+c)))
    def read(m):
        return mul(mul(left,m),right)

    original=assemble(base,0,0)
    da,db=assemble(0,1,0),assemble(0,0,1)
    start,H=schur(original,n)
    first,mixed=variation(original,n,H,start,da,db)
    assert not any(map(any,read(first))) and not any(map(any,read(start)))
    sample,_=schur(assemble(base,1,1),n)
    raw=read(sample)
    assert raw==read(mixed)
    output=[[(-n*base/ Q(4))*x for x in row] for row in raw]
    assert output==mul(a,b)
    return dict(m=r,k=k,n=c,base=base,measured=raw,output=output)


def main():
    a,b=[[1,2],[3,-1]],[[2,-1],[1,2]]
    tests=[trial(a,b,4)]
    rng=Random(891)
    # Independent bordered-minor check in response.variation is factorial in k.
    for r,k,c in ((1,1,1),(2,3,4),(4,2,5),(3,4,2)):
        def matrix(h,w):
            return [[Q(rng.randrange(-19,20),4) for _ in range(w)] for _ in range(h)]
        tests.append(trial(matrix(r,k),matrix(k,c),5))
    return tests


if __name__=='__main__':
    print(json.dumps(main(),indent=2,default=str))
