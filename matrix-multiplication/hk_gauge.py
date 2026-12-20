"""An index-basis change for the 15 Hopcroft--Kerr products.

Run python3 -B -S hk_gauge.py. See hk-gauge.md for the rectangular price.
"""
from itertools import product

from hk_maps import HK
from weighted_lita import Tape


INPUTS = 20
OUTPUT = 22
P = ((0,0,1),(0,1,-1),(1,0,0))
Q = ((0,1),(1,0))
R = ((0,1,1),(0,0,-1),(1,0,0))
DUAL_P = ((0,1,1),(0,1,0),(1,0,0))
DUAL_Q = Q
DUAL_R = ((0,1,0),(0,1,-1),(1,0,0))


def maps():
    """Signed wire references. The third circuit is the forward test."""
    left,right,test = Tape(6),Tape(6),Tape(9)
    a,b,c,d,e,f,g,h,i = range(1,10)

    add = left.add
    u = add(e,f)
    v = add(c,-u)
    w = add(c,-e)
    x = add(d,v)
    y = add(b,x)
    z = add(y,-w)
    m = add(a,e)
    n = add(a,u)
    left.outputs = (u,x,b,a,d,add(b,n),f,-v,c,w,add(a,y),n,y,z,m)

    add = right.add
    u = add(c,-f)
    v = add(b,u)
    w = add(v,-e)
    x = add(w,-d)
    y = add(b,c)
    z = add(y,-x)
    m = add(a,-c)
    n = add(a,-u)
    right.outputs = (y,-f,d,a,e,z,-w,v,b,u,m,-x,-n,-add(n,-d),add(a,x))

    add = test.add
    u = add(d,-g)
    v = add(b,c)
    w = add(f,-i)
    x = add(w,-h)
    y = add(a,-add(b,d))
    test.outputs = (add(add(h,i),-d),-add(h,u),y,add(y,-add(c,-g)),e,d,
                    -add(v,-f),x,add(e,x),add(b,w),u,add(v,-d),-add(b,-u),b,v)
    return left,right,test


def transformed(form,X,Y):
    """Row-major flattening of X^T * form * Y."""
    m = len(Y)
    indices = [(*divmod(abs(s)-1,m), 1 if s>0 else -1) for s in form]
    return tuple(sum(sign*X[a][i]*Y[b][j] for a,b,sign in indices)
                 for i,j in product(range(len(X)),range(m)))


def verify():
    for x,y in ((P,DUAL_P),(Q,DUAL_Q),(R,DUAL_R)):
        for i,j in product(range(len(x)),repeat=2):
            if sum(a*b for a,b in zip(x[i],y[j],strict=True)) != int(i==j):
                raise ArithmeticError("index duality")
    circuits = maps()
    changes = ((P,Q),(DUAL_Q,R),(DUAL_R,DUAL_P))
    cols = []
    for slot,(t,(x,y)) in enumerate(zip(circuits,changes,strict=True)):
        vectors = [t.apply([int(i==j) for j in range(t.n)]) for i in range(t.n)]
        if tuple(zip(*vectors,strict=True)) != tuple(transformed(row[slot],x,y) for row in HK):
            raise ArithmeticError(("source directions",slot))
        if len(t.gates)!=(10,10,16)[slot] or t.scales:
            raise ArithmeticError(("linear charge",slot))
        cols.append(vectors)
    for i,j,k in product(range(6),range(6),range(9)):
        value = sum(x*y*z for x,y,z in zip(cols[0][i],cols[1][j],cols[2][k],strict=True))
        if value!=int(i%2==j//3 and j%3==k//3 and k%3==i//2):
            raise ArithmeticError(("tensor coefficient",i,j,k))
    for u in range(15):
        result = circuits[2].transpose([int(u==i) for i in range(15)])
        if result!=[row[u] for row in cols[2]]:
            raise ArithmeticError(("test transpose",u))
    if INPUTS!=20 or OUTPUT!=16+15-9:
        raise ArithmeticError("rectangular price")
    print("Verified 45 transformed directions and 324 coefficients. Linear counts 10+10+22.")


def examples():
    from path_prices import tables
    from weighted_cover import rim_minimum

    for n,q,old,price in ((30,1,48837,48700),(18,4,25299,25227)):
        tab = tables(n,closing=True,gauge=True,charges=(1,q))[0]
        x,y,h = n//3,n//2,n//6
        children = 15*(tab.value[x]+4*tab.value[h]+x*x)
        if (tab.path[n]!=-1 or tab.value[n]!=children+22*x*y+21*x*x
                or rim_minimum(tab,n)[0]!=old
                or children+INPUTS*x*y+OUTPUT*x*x!=price):
            raise ArithmeticError(("matched control",n,q))
        print("Real order",n,"product price",q,"tiled control",old,"new bound",price)


if __name__=="__main__":
    verify()
    examples()
