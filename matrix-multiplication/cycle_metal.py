"""Generate Metal for the eight-term six-torsor tensor in cycle_eight.

All grids and projections store row-major tiles. A 16 by 16 tile has
four 8 by 8 components in the order a,d,u,v of the paper. The binary
digit acts on the outermost bit and commutes with all six grid axes.
"""
import cycle_eight as ce

HEADER = """#include <metal_stdlib>
using namespace metal;

// One SIMD group per 8x8 product. Two independent four-term dot chains.
inline float2 dot8(float2 a, float2 b, uint lane) {
    float2 lo, hi;
    #pragma unroll
    for (uint k=0; k<8; ++k) {
        float x = simd_shuffle(a[k&1], ushort((lane&28)+(k>>1)));
        float2 y = simd_shuffle(b, ushort(4*k+(lane&3)));
        if (k==0) lo = x*y;
        else if (k==4) hi = x*y;
        else if (k<4) lo = fma(float2(x),y,lo);
        else hi = fma(float2(x),y,hi);
    }
    return lo+hi;
}
"""


def index(items, base, start="0u"):
    for item in items:
        start = f"({start}*{base}+{item})"
    return start


def unpack(value, axes, base, prefix="p"):
    return "".join(f"    uint {prefix}{i} = ({value}/{base**j}u)%{base}u;\n"
                   for j,i in enumerate(reversed(axes)))


def tree(args):
    vals = list(args)
    while len(vals)>1:
        vals = [f"({a}+{b})" for a,b in zip(vals[::2],vals[1::2])] + (
            vals[-1:] if len(vals)%2 else [])
    return vals[0]


def partner(s, j):
    return 3-s-ce.ORDER[s][j//2]


def quadrant(c, s):
    r, k = ce.ORDER[s]
    return 2*((c>>r)&1)+((c>>k)&1)


def sign(condition, expr):
    return f"(({condition}) ? -({expr}) : ({expr}))" if condition else expr


def enter_exit(t, binary, s):
    # Each digit map stores the t copies in 0..t-1 and the pivot at t.
    # The exceptional surviving copy has physical label g, the missing slot.
    n = 16*t*t*(1+binary)
    offset = (n//2)//4
    addr = index([f"d{i}" for i in range(4)], "D", "q")
    lines = f"""kernel void io{s}(device const float4 *src, device float4 *dst,
                     uint id [[thread_position_in_grid]]) {{
    uint v=id%16, q=id/{16*t**4}u;
{unpack("id/16u",range(4),t,"d")}
    uint r=(((q/2)*T+d0)*T+d1)*8+v/2;
    uint c=(((q%2)*T+d2)*T+d3)*2+v%2;
    uint loc=r*{n//4}u+c, grid={addr}*V+v;
"""
    parity = "+".join(f"point(d{j},{s},{partner(s,j)})" for j in range(4) if s>partner(s,j))
    if parity:
        lines += f"    bool neg = ({parity})&1u;\n"
    if s<2:
        lines += "    float4 a=src[loc];\n"
        names = ["a"]
        if binary:
            lines += f"""    float4 b=src[loc+{offset}u], c0=src[loc+{offset*n}u];
    float4 d=src[loc+{offset*(n+1)}u];
    float4 u={"c0+d" if s==0 else "a+b"}, v0={"a+b" if s==0 else "c0+d"};
"""
            names += ["d","u","v0"]
        for j,x in enumerate(names):
            lines += f'    dst[grid+{16*j}u]={sign("neg" if parity else "",x)};\n'
    else:
        for j,x in enumerate(["a","d","u","v0"] if binary else ["a"]):
            lines += f'    float4 {x}={sign("neg",f"src[grid+{j*16}u]")};\n'
        if binary:
            lines += f"""    dst[loc]=a+u;
    dst[loc+{offset}u]=v0;
    dst[loc+{offset*n}u]=u;
    dst[loc+{offset*(n+1)}u]=d+v0;
"""
        else:
            lines += "    dst[loc]=a;\n"
    return lines+"}\n"


def axis_pass(t, s, j):
    # After j axes the first j extents are t+1. Avoid even reading
    # uninitialized padding. One thread per fibre on the forward pass.
    h = partner(s,j)
    step = (t+1)**(3-j)
    lines = f"""kernel void ax{s}_{j}(device float4 *g, uint id [[thread_position_in_grid]]) {{
    uint lane=id%V, z=id/V;
"""
    for i in reversed(range(4)):
        if i!=j:
            size = "D" if i<j else "T"
            lines += f"    uint d{i}=z%{size}; z/={size};\n"
    addr = index(["0u" if i==j else f"d{i}" for i in range(4)], "D", "z")
    lines += f"    uint b={addr}*V+lane, stride={step}u*V;\n"
    if s<2:
        terms = []
        for k in range(t):
            p = k+2 if k else 3-s-h
            terms.append(("-" if (p+h)%2==0 else "")+f"g[b+{k}u*stride]")
        lines += f"    g[b+T*stride]={tree(terms)};\n"
    else:
        lines += f"""    float4 sum=g[b+T*stride];
    #pragma unroll
    for (uint k=0; k<T; ++k)
        g[b+k*stride] += ((point(k,2,{h})+{h})&1u) ? sum : -sum;
"""
    return lines+"}\n"


def star(m, omit):
    s = omit//2
    axes = [i for i in range(6) if i!=omit and i!=0]
    lines = f"""kernel void star{omit}(device const float4 *g, device float4 *out,
        constant uint *params, uint id [[thread_position_in_grid]]) {{
    uint lane=id%V;
{unpack("id/V",axes,m)}"""
    if omit:
        lines += "    uint p0=params[0];\n"
    if omit!=1:
        lines += "    p1+=params[1];\n"
    terms = []
    for c in ce.CODES:
        if omit not in ce.OMIT[c][s]:
            continue
        active = ce.AXES[c][s]
        digit = [f"digit(p{i},{partner(s,j)})" for j,i in enumerate(active)]
        b = index(digit,"D",str(quadrant(c,s))+"u")
        valid = " && ".join(f"p{i}!={s}" for i in active)
        term = ("-" if ce.sign(c,s)<0 else "")+f"g[{b}*V+lane]"
        terms.append(f"(({valid}) ? {term} : float4(0))")
    assert len(terms)==4
    dest = "id+params[1]*M*M*M*M*V" if omit==1 else "id"
    return lines+f"    out[{dest}]={tree(terms)};\n}}\n"


def product(m, binary):
    # One threadgroup holds p0 through p3 fixed. Each SIMD group owns
    # several rows. At round r each live row x visits y=x+r mod m.
    count = 4 if binary else 1
    lines = f"""kernel void multiply8(
        device const float2 *a0, device const float2 *a1,
        device const float2 *b2, device const float2 *b3,
        device float2 *w4, device float2 *w5, constant uint *params,
        uint id [[thread_position_in_grid]]) {{
    uint lane=id%32, group=(id/32)%8, f=id/256, p0=params[0];
    uint j1=f/(M*M), p1=j1+params[1], p2=(f/M)%M, p3=f%M;
    threadgroup float2 cols[M*2*V];
    float2 rows[{(m+7)//8}][{count}];
    for (uint r=0; r<M; ++r) {{
      #pragma unroll
      for (uint e=0; e<{(m+7)//8}; ++e) {{
        uint p4=group+8*e;
        if (p4>=M) continue;
        uint p5=(p4+r)%M;
        bool live=true;
"""
    for s in ce.SLOTS:
        own = (2*s,2*s+1)
        foreign = "+".join(f"uint(p{j}=={s})" for j in range(6) if j not in own)
        lines += f"        live &= !(p{own[0]}=={s} && p{own[1]}=={s}) && {foreign}<=1;\n"
    lines += f"""        float2 v[{count}]={{}};
        if (live) {{
    uint offset=(p4*M+p5)*(2*V)+lane, stride=M*M*(2*V);
    uint i=f*stride+offset, j=((params[2]*M+p2)*M+p3)*stride+offset;
    uint k=(j1*M+p3)*stride+offset, l=(j1*M+p2)*stride+offset;
    bool neg=(p0+p1+p2+p3+r)&1u;
"""
    for h,name in enumerate(("a","d","u","v")[:count]):
        lines += f"""    float2 x{name}=a0[i+{32*h}]+a1[j+{32*h}];
    float2 y{name}=b2[k+{32*h}]+b3[l+{32*h}];
"""
    if binary:
        lines += """    float2 xh=xa+xd, yh=ya+yd;
    float2 r1=dot8(xh,yh,lane), r2=dot8(xu,ya,lane);
    float2 r3=dot8(xa,yu-yh,lane), r4=dot8(xd,yv-yh,lane);
    float2 r5=dot8(xv,yd,lane), r6=dot8(xu-xh,yu,lane);
    float2 r7=dot8(xv-xh,yv,lane), h=r1-r2-r5;
    float2 za=h+r7, zd=h+r6, zu=r2+r4, zv=r3+r5;
"""
    else:
        lines += "    float2 za=dot8(xa,ya,lane);\n"
    for h,name in enumerate(("a","d","u","v")[:count]):
        lines += f"    v[{h}]=neg ? -z{name} : z{name};\n"
    return lines+f"""        }}
        #pragma unroll
        for (uint h=0; h<{count}; ++h) {{
            uint b=p5*(2*V)+32*h+lane;
            float2 sum = r ? cols[b]+v[h] : v[h];
            rows[e][h] = r ? rows[e][h]+v[h] : v[h];
            if (r+1==M) {{
                w4[f*M*(2*V)+b]=sum;
                w5[(f*M+p4)*(2*V)+32*h+lane]=rows[e][h];
            }} else cols[b]=sum;
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
}}
"""

def merge(t, c):
    # Accumulate over slabs when the second omission is 0 or 1.
    ax = ce.AXES[c][2]
    omit, free = sorted(ce.OMIT[c][2], reverse=True)
    assert omit in (4,5) and free in range(4)
    rest = [i for i,p in enumerate(ax) if p>=2]
    lines = f"""kernel void merge{c}(device const float4 *w, device float4 *z,
              constant uint *params, uint id [[thread_position_in_grid]]) {{
    uint p0=params[0], lane=id%V;
{unpack("id/V",rest,t+1,"d")}"""
    if free!=1:
        lines += f"""    uint j1=id/({(t+1)**len(rest)}u*V), p1=j1+params[1];
    if (p1==2) return;
"""
    for j,p in enumerate(ax):
        h = partner(2,j)
        lines += (f"    uint p{p}=point(d{j},2,{h});\n" if p>=2 else
                  f"    uint d{j}=digit(p{p},{h});\n")
    addr = index([f"d{i}" for i in range(4)],"D",str(quadrant(c,2))+"u")
    axes = [i for i in range(1,6) if i!=omit]
    src = index(["0u" if i==free else "j1" if i==1 else f"p{i}" for i in axes],"M")
    lines += f"    uint b={src}*V+lane;\n"
    if free:
        step = (t+2)**(3-axes.index(free))
        term = tree(f"w[b+{j*step}u*V]" for j in range(2 if free==1 else t+2))
    else:
        term = "w[b]"
    return lines+f"    z[{addr}*V+lane]+={term};\n}}\n"


def rows_per_batch(t,binary):
    # Use three strips at 8192 to bound the resident left-star scratch.
    return 6 if binary and t==16 else t+2


def build(t, binary):
    assert 2<=t<=16 and t%2==0 and binary in (0,1)
    m, d = t+2, t+1
    v = 16*(1+3*binary)  # float4 lanes per tile
    grid = 4*d**4*v
    strip = rows_per_batch(t,binary)
    assert m%strip==0
    space = dict(x=grid, y=grid, z=grid, a0=2*m**4*v, a1=strip*m**4*v,
                 b2=2*m**3*v, b3=2*m**3*v, w4=2*m**3*v, w5=2*m**3*v)
    code = HEADER+f"""
constant uint T={t}, D={d}, M={m}, V={v};
inline uint point(uint k, uint s, uint h) {{
    return k==T ? h : k==0 ? 3-s-h : k+2;
}}
inline uint digit(uint p, uint h) {{
    return p==h ? T : p<3 ? 0u : p-2;
}}
kernel void zero_grid(device float4 *g, uint id [[thread_position_in_grid]]) {{
    g[id]=float4(0);
}}
"""
    steps = []

    def emit(name, threads, buffers, *params):
        stage = dict(name=name,threads=threads,source="torsor.metal",buffers=buffers.split())
        if params:
            stage["params"] = list(params)
        steps.append(stage)

    for s,dst in enumerate(("x","y","z")):
        code += enter_exit(t,binary,s)
        for j in range(4):
            code += axis_pass(t,s,j)
        if s!=2:
            emit(f"io{s}",4*t**4*16,("a " if s==0 else "b ")+dst)
            for j in range(4):
                emit(f"ax{s}_{j}",4*d**j*t**(3-j)*v,dst)
    code += "".join(star(m,i) for i in range(4))
    code += product(m,binary)
    code += "".join(merge(t,c) for c in ce.CODES)
    emit("zero_grid",grid,"z")
    for start in range(0,m,strip):
        for i in range(strip):
            emit("star1",m**4*v,"x a1",start+i,i)
        for j in range(0,m,2):
            emit("star0",space["a0"],"x a0",0,j)
            for i in range(strip):
                p0 = start+i
                emit("star2",space["b2"],"y b2",p0,j)
                emit("star3",space["b3"],"y b3",p0,j)
                emit("multiply8",2*m*m*256,"a0 a1 b2 b3 w4 w5",p0,j,i)
                for c in ce.CODES:
                    omit, free = sorted(ce.OMIT[c][2],reverse=True)
                    if free and p0==2:
                        continue
                    size = d**(3 if free<2 else 2)*(1 if free==1 else 2)
                    emit(f"merge{c}",size*v,f"w{omit} z",p0,j)
            if (j+2<m or start+strip<m) and j%6==4:
                steps[-1]["split_after"] = True
    for j in reversed(range(4)):
        emit(f"ax2_{j}",4*d**j*t**(3-j)*v,"z")
    emit("io2",4*t**4*16,"z out")
    return code, steps, {k:a*16 for k,a in space.items()}
