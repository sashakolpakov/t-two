"""Exact matrix checks and Metal source for three-point and standard binary digits."""
from fractions import Fraction as F
from functools import cache
from itertools import product, permutations
from math import prod, sqrt

import blocked_bench as bb
import tile_maps as tm

ORDER = tuple(permutations(range(3)))


def edge(a,b,c,d,h):
    """The six entries of (lambda_i A (q_j-q_i)) in the order 01,02,10,12,20,21."""
    u,v = b*h,c*(1/h)
    p = a+d
    w = u+v
    return {(0,1):u-a,(0,2):-(a+u),(1,0):(w-p)*F(1,2),
            (1,2):u-d,(2,0):-(p+w)*F(1,2),(2,1):-(d+u)},p


def forward(slot,h,a,b,c,d):
    e,p = edge(a,b,c,d,h)
    return [p]+[e[t[slot],t[(slot+1)%3]] for t in ORDER]


def backward(h,*values):
    p = values[0]
    t = {(k,i):x for (i,j,k),x in zip(ORDER,values[1:],strict=True)}
    mid = (t[1,0]-t[2,0])*F(1,2)
    diag = p-(t[1,0]+t[2,0])*F(1,2)
    u = mid+(t[0,1]-t[0,2])+(t[1,2]-t[2,1])
    # The forward test consumes C, so return the transpose of its adjoint.
    return diag-(t[0,1]+t[0,2]),mid*(1/h),u*h,diag-(t[1,2]+t[2,1])


def binary(data,slot,kind):
    if kind=="s":
        return [bb.left,bb.right,bb.combine][slot](*data)
    h = dict(q=1/sqrt(3),z=F(1,2),r=F(1))[kind]
    return backward(h,*data) if slot==2 else forward(slot,h,*data)


def check_binary(kind):
    basis = [[int(i==j) for i in range(4)] for j in range(4)]
    x,y = [[binary(z,s,kind) for z in basis] for s in range(2)]
    for i,j in product(range(4),repeat=2):
        v = binary([a*b for a,b in zip(x[i],y[j],strict=True)],2,kind)
        assert all(abs(a-int(i%2==j//2 and k==2*(i//2)+j%2))<1e-12 for k,a in enumerate(v))
    w = [binary([int(i==j) for i in range(7)],2,kind) for j in range(7)]
    weights = [prod(sum(a*a for a in row) for row in triple)
               for triple in zip(zip(*x),zip(*y),w,strict=True)]
    return weights


class Expr:
    def __init__(self,text,lines):
        self.text,self.lines = text,lines

    def __neg__(self):
        return Expr("(-"+self.text+")",self.lines)

    def op(self,op,text):
        sym = "w"+str(len(self.lines))
        self.lines.append(f"    float {sym}={self.text}{op}{text};")
        return Expr(sym,self.lines)

    def __add__(self,y):
        return self.op("+",y.text)

    def __sub__(self,y):
        return self.op("-",y.text)

    def __mul__(self,c):
        return self.op("*",f"({float(c):.17e}f)")


def transform(v,slot,kinds):
    shape = [7 if slot==2 else 4]*len(kinds)
    for j in (reversed(range(len(kinds))) if slot==2 else range(len(kinds))):
        v = tm.axis(v,shape,j,4 if slot==2 else 7,
                    lambda *x:binary(x,slot,kinds[j]))
    return v


def prefix(k):
    """Signed coefficients on the k outer Strassen axes."""
    forms = bb.forms()
    for terms in product(range(7),repeat=k):
        result = []
        for rows in forms:
            v = [1]
            for t in terms:
                v = [a*b for a in v for b in rows[t]]
            result.append([(tm.cell(i,k),a) for i,a in enumerate(v) if a])
        yield result


def inner(v,slot,kind,tapes):
    if tapes is None:
        return transform(v,slot,kind)
    if slot==2:
        raw = tapes[slot].transpose(v)
        return [raw[4*c+r] for r,c in (tm.cell(i,2) for i in range(16))]
    raw = [None]*16
    for j,t in enumerate(v):
        r,c = tm.cell(j,2)
        raw[4*r+c] = t
    return tapes[slot].apply(raw)


def metal(n,d,kind,tapes=None):
    """Compute one outer term at a time. Every inner product is a batched GEMM."""
    e = 2 if tapes is not None else len(kind)
    k = d-e
    m = n>>d
    assert 0<=k<=3 and n==m<<d
    batch = 48 if tapes is not None else 7**e
    offsets = [m*(r*n+c) for r,c in (tm.cell(j,e) for j in range(4**e))]
    local = f"    uint j=(i/{m}u)*{n}u+i%{m}u;"
    header = """#include <metal_stdlib>
using namespace metal;

inline float getterm(device const float *a,uint base,uint offset) {
    float x=a[base+(offset & 0x3fffffffu)];
    return as_type<float>(as_type<uint>(x) ^ (offset & 0x80000000u));
}
inline void emit(device float *out,uint base,uint offset,float x) {
    uint pos=base+(offset & 0x3fffffffu);
    float t=as_type<float>(as_type<uint>(x) ^ (offset & 0x80000000u));
    out[pos]=(offset & 0x40000000u) ? out[pos]+t : t;
}
"""
    shader = [header]
    path = f"{kind}{d}.metal"
    stages = []
    packed,added,seen = {},{},set()
    total = 0
    for x,y,z in prefix(k):
        def param(cell,sign):
            r,c = cell
            addr = (n>>k)*(r*n+c)
            assert addr < (1<<30)
            return addr|((sign<0)<<31)
        def step(name,keys,params):
            return dict(name=name,source=path,threads=m*m,buffers=keys.split(),params=params)
        nx,ny,out = len(x),len(y),len(z)
        name = f"pack_{nx}_{ny}"
        if name not in packed:
            shader.extend([f"""kernel void {name}(device const float *a,device const float *b,
             device float *x,device float *y,constant uint *p,uint i [[thread_position_in_grid]]) {{""",local])
            count = 0
            for s,arg,dst,indices in [(0,"a","x",range(nx)),(1,"b","y",range(nx,nx+ny))]:
                for j,t in enumerate(offsets):
                    value = "+".join(f"getterm({arg},j+{t}u,p[{index}])" for index in indices)
                    shader.append(f"    float {arg}{j}={value};")
                    count += len(indices)-1
                start = len(shader)
                v = inner([Expr(f"{arg}{j}",shader) for j in range(len(offsets))],s,kind,tapes)
                count += len(shader)-start
                assert len(v)==batch
                for h,a in enumerate(v):
                    shader.append(f"    {dst}[i+{h*m*m}u]={a.text};")
            packed[name] = count
            shader.append("}")
        total += packed[name]
        stages.append(step(name,"a b x y",[param(*a) for a in x+y]))
        stages.append(dict(gemm=[m,m,m,batch],buffers=["x","y","z"]))
        name = f"scatter_{out}"
        if name not in added:
            shader.extend([f"""kernel void {name}(device const float *z,device float *out,
             constant uint *p,uint i [[thread_position_in_grid]]) {{""",local])
            for j in range(batch):
                shader.append(f"    float z{j}=z[i+{m*m*j}u];")
            start = len(shader)
            result = inner([Expr(f"z{j}",shader) for j in range(batch)],2,kind,tapes)
            added[name] = len(shader)-start
            for t,value in zip(offsets,result,strict=True):
                for h in range(out):
                    shader.append(f"    emit(out,j+{t}u,p[{h}],{value.text});")
            shader.append("}")
        total += added[name]+sum(c in seen for c,_ in z)*len(offsets)
        stages.append(step(name,"z out",[param(c,a)|((c in seen)<<30) for c,a in z]))
        seen.update(c for c,a in z)
    assert len(seen)==4**k
    stats = dict(leaf=m,batch=batch,groups=7**k,products=7**k*batch*m**3,linear=total*m*m,
                 total=(7**k*batch*(2*m-1)+total)*m*m)
    return path,"\n".join(shader)+"\n",stages,stats


if __name__=="__main__":
    assert sum(check_binary("s"))==sum(check_binary("r"))==32
    assert sum(check_binary("z"))==F(2899,128)
    assert abs(sum(check_binary("q"))-200/9)<1e-12
    for kind in ("ss","qq","zz"):
        for d in (3,4):
            print(kind,d,metal(8192,d,kind)[-1])
