"""Tensor-square Strassen in one Metal SIMD group."""
import re
from itertools import product
import register_basis as rb

rl = rb.rl
V = range(4)
J = range(7)


def row(i,j):
    return 2*(i//2)+j//2


def col(i,j):
    return 2*(i%2)+j%2


def S(a,b,c,d):
    return a,a+b,c+d,d


def D(p,q,r,s,t,u,v):
    w = p+r+s
    return w+v,r+t,q+s,w+u


def restore(a,b,c,d):
    return a-b,b,c,d-c


def axis(table, high, f):
    """Change one digit of a block array, preserving the other."""
    def key(i,j):
        return (i,j) if high else (j,i)
    pairs = [key(i,j) for i,j in table]
    n = max(i for i,j in pairs)+1
    m = max(j for i,j in pairs)+1
    return {key(r,j):v for j in range(m)
            for r,v in enumerate(f(*(table[key(i,j)] for i in range(n))))}


def forms(side, basis):
    return ((rb.left, rb.right) if basis else (rl.bb.left, rl.bb.right))[side]


def transform(x):
    return axis(axis(x,False,S),True,S)


def expand(x,side,basis=True):
    f = forms(side,basis)
    return axis(axis(x,True,f),False,f)


def close(p):
    x = axis(axis(p,False,D),True,D)
    return axis(axis(x,True,restore),False,restore)


def kernel(n,batch,basis=True,cluster=4,unroll=1,stream=True):
    """Emit the square on the same 32x32 tiles as register_leaf.kernel."""
    assert n % 32 == 0 and batch>0 and unroll>=1
    g = n//32
    cluster = min(g,cluster)
    assert cluster>0 and not g%cluster
    t = n//8
    lines = [rl.HEADER, f"""kernel void leaf(device const float4 *x,device const float4 *y,
        device float2 *z,uint id [[thread_position_in_grid]]) {{
    uint g=id/32, lane=id%32;
    uint off=g/{g*g}*{n*n//4}+lane;
    g%={g*g};
    uint row=(g/{cluster})%{g}*4, col=(g%{cluster}+g/{cluster*g}*{cluster})*4;
    x+=off+row*{t*16}; y+=off+col*16;
    z+=(off-lane)*2+lane+(row*{t}+col)*32;"""]
    p = {}
    for i,j in product(J,repeat=2):
        name = f"p{i}_{j}"
        lines.append(f"float2 {name}=0.0f;")
        p[i,j] = rl.Vec(lines,name)
    lines.append(f"#pragma unroll {unroll}")
    lines.append(f"for (uint k=0; k<{t}; k+=4) {{")
    def load(side):
        prefix = "xy"[side]
        raw = {}
        for i,j in product(V,repeat=2):
            r,c = row(i,j),col(i,j)
            ptr = "k" if not side else f"k*{t}"
            base = f"{prefix}{r}_{c//2}"
            if c%2==0:
                lines.append(f"float4 {base}={prefix}[({ptr}+{r*t+c})*16];")
            raw[i,j] = rl.Vec(lines,base+(".zw" if c%2 else ".xy"))
        return raw
    def emit(i,x,y):
        for j in J:
            lines.append(f"mac(p{i}_{j},{x[j].name},{y[j].name});")
    inputs = load(0), load(1)
    if stream:
        a,b = [axis(x,True,forms(side,basis)) for side,x in enumerate(inputs)]
        for i in (2,3,5,6,1,4,0):
            emit(i,forms(0,basis)(*(a[i,j] for j in V)),
                 forms(1,basis)(*(b[i,j] for j in V)))
    else:
        a,b = [expand(x,side,basis) for side,x in enumerate(inputs)]
        for i in J:
            emit(i,[a[i,j] for j in J],[b[i,j] for j in J])
    assert sum(line.startswith("float2 w") for line in lines)==(66 if basis else 110)
    lines.append("}")
    start = len(lines)
    out = close(p)
    assert len(lines)-start==82
    for i,j in product(V,repeat=2):
        index = row(i,j)*t+col(i,j)
        lines.append(f"z[{index*32}]={out[i,j].name};")
    lines.append("}")
    return "\n".join(lines),dict(name="leaf",source="leaf.metal",
                                threads=32*g*g*batch,buffers=["x","y","z"])


def bill(k,rank,n,outer,basis=True,shared=True):
    """All sums include the first add into zero and discarded SIMD halves."""
    assert k%32==n%k==0 and rank>0
    groups = rank*(k//32)**2
    iterations = groups*(k//32)
    products = iterations*49*512
    maps = 64*((66 if basis else 110)*iterations+82*groups)
    front = 4*(n*n if shared else rank*k*k) if basis else 0
    return dict(products=products,inner_maps=maps,basis_adds=front,leaf=k//4,
                tiles=rank*49,total=2*products+maps+front+outer)
