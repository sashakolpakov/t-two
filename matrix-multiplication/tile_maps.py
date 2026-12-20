"""Generate fused order-two maps for Cartesian complex GEMM with MPS leaves."""
from itertools import product
from math import prod


def axis(data,shape,j,width,apply):
    stride = prod(shape[j+1:])
    old = shape[j]
    out = [None]*(len(data)//old*width)
    for group in range(len(data)//old//stride):
        for offset in range(stride):
            args = [data[(group*old+k)*stride+offset] for k in range(old)]
            vec = apply(*args)
            assert len(vec)==width
            for k,x in enumerate(vec):
                out[(group*width+k)*stride+offset] = x
    shape[j] = width
    return out


def left(a,b,c,d):
    return a,b,d,c+d


def right(e,f,g,h):
    return e,g,h,f-e


def left_inner(a,b,d,s):
    u = s-a
    return a,b,b-u,d,s,u,d-u


def right_inner(e,g,h,t):
    v = h-t
    return e,g,h,v-g,t,v,v-e


def reduce_inner(p0,p1,p2,p3,p4,p5,p6):
    r = (p0+p5)+p6
    return p0+p1,p2-p6,r-p3,r+p4


def restore(x,y,z,w):
    return x,y+w,z,w


def transform(data,d,slot):
    """Commute the exterior basis changes out of all internal tensor factors."""
    shape = [7 if slot==2 else 4]*d
    steps = [[(4,left),(7,left_inner)],[(4,right),(7,right_inner)],
             [(4,reduce_inner),(4,restore)]][slot]
    for width,op in steps:
        for j in (reversed(range(d)) if slot==2 else range(d)):
            data = axis(data,shape,j,width,op)
    return data


def cell(k,d):
    """Pair row and column bits, most significant digit first."""
    row = col = 0
    for j in reversed(range(d)):
        row = row*2+((k>>(2*j+1))&1)
        col = col*2+((k>>(2*j))&1)
    return row,col


def verify_maps(d):
    """Evaluate every coefficient of the generated real bilinear map exactly."""
    size = 4**d
    basis = [[int(i==j) for j in range(size)] for i in range(size)]
    lefts,rights = [[transform(v,d,s) for v in basis] for s in (0,1)]
    for i,j in product(range(size),repeat=2):
        h,k = cell(i,d)
        l,m = cell(j,d)
        result = transform([x*y for x,y in zip(lefts[i],rights[j],strict=True)],d,2)
        assert result==[int(k==l and cell(t,d)==(h,m)) for t in range(size)]
    return size**3


class Wire:
    def __init__(self,name,lines):
        self.name,self.lines = name,lines

    def combine(self,sign,other):
        name = "w"+str(len(self.lines))
        self.lines.append(f"    float {name}={self.name}{sign}{other.name};")
        return Wire(name,self.lines)

    def __add__(self,other):
        return self.combine("+",other)

    def __sub__(self,other):
        return self.combine("-",other)


def source(n,d):
    """One thread owns all block digits above one position of an MPS leaf."""
    m = n>>d
    assert n==m*(1<<d)
    lines = ["""#include <metal_stdlib>
using namespace metal;
inline float project(float2 z,uint s,bool gauss) {
    if (gauss) return s==0 ? z.x : (s==1 ? z.y : z.x+z.y);
    float h=z.y*0.5773502691896258f;
    return s==0 ? z.x+h : (s==1 ? 2*h : z.x-h);
}
kernel void pack_inputs(device const float2 *a,device const float2 *b,device float *x,
                 device float *y,constant uint2 &args,uint i [[thread_position_in_grid]]) {"""]
    local = f"    uint j=(i/{m}u)*{n}u+i%{m}u;"
    lines.append(local)
    loc = [f"j+{(r*n+c)*m}u" for r,c in (cell(k,d) for k in range(4**d))]
    gates = 0
    for s,inp,dst in [(0,"a","x"),(1,"b","y")]:
        for k,pos in enumerate(loc):
            lines.append(f"    float {inp}{k}=project({inp}[{pos}],args.x,args.y!=0);")
        a = [Wire(f"{inp}{i}",lines) for i in range(4**d)]
        start = len(lines)
        v = transform(a,d,s)
        gates += len(lines)-start
        for k,w in enumerate(v):
            lines.append(f"    {dst}[i+{m*m*k}u]={w.name};")
    lines.append("""}
kernel void unpack_output(device const float *z,device float2 *out,constant uint2 &args,
                   uint i [[thread_position_in_grid]]) {""")
    lines.append(local)
    for k in range(7**d):
        lines.append(f"    float z{k}=z[i+{m*m*k}u];")
    v = [Wire(f"z{k}",lines) for k in range(7**d)]
    start = len(lines)
    c = transform(v,d,2)
    gates += len(lines)-start
    assert gates==3*d*4**d//4+4*(7**d-4**d)
    for pos,w in zip(loc,c,strict=True):
        lines.append(f"""    {{
        uint a={pos};
        float r={w.name};
        if (args.x==0) out[a]=float2(r,0);
        else if (args.x==1) out[a]=float2(out[a].x,r);
        else {{
            float2 pq=out[a];
            float u=pq.x-pq.y,v=pq.x-r;
            out[a]=args.y ? float2(u,r-pq.x-pq.y) : float2(u-0.5f*v,0.8660254037844386f*v);
        }}
    }}""")
    lines.append("}")
    return "\n".join(lines)+"\n",gates
