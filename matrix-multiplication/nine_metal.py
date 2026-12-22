"""Stream the 27-row nine-label grid on Metal, one or two fixed axes at a time."""
from itertools import product
from math import isqrt
import re

import beyond_six as bs
import cycle_metal as cm
import cycle_native as cn
import cycle_gpu as cg

NAME = "9-wide"
ROWS = bs.GRIDS[NAME][1]
COVERS = ((0,3,4,7),(3,5,6,7),(1,2,5,6))


def cover(i,s):
    return next(j for j in COVERS[s] if ROWS[i][s]>>j&1)


def axes(i,s):
    return [j for h in bs.cycle.ORDER[s] for j in bs.bits(ROWS[i][h])]


def partner(s,j):
    return 3-s-bs.cycle.ORDER[s][j//3]


def flat(labels,base="M",prefix="p",start="0u"):
    return cm.index([f"{prefix}{j}" for j in labels],base,start)


def maps(t,k,s):
    n = 3*t**3*k
    v = k*k//2
    # Use float2 for the pair of row-major entries in a fragment lane.
    text = f"""kernel void io{s}(device const float2 *src,device float2 *dst,
        uint id [[thread_position_in_grid]]) {{
    uint l=id%V, pos=pair_pos(l%32), tile=l/32, q=id/{t**6*v}u;
{cm.unpack("id/V",range(6),t,"d")}
    uint r={flat(range(3),"T","d","q/3")}*{k}u+(tile/{k//8})*8+pos/4;
    uint c={flat(range(3,6),"T","d","q%3")}*{k//2}u+(tile%{k//8})*4+pos%4;
    uint raw=r*{n//2}u+c, b={flat(range(6),"D","d","q")}*V+l;
"""
    parity = "+".join(f"point(d{j},{s},{partner(s,j)})" for j in range(6) if s>partner(s,j))
    dst,src = ("dst[b]","src[raw]") if s<2 else ("dst[raw]","src[b]")
    text += f"    {dst}="+cm.sign(f"({parity})&1u" if parity else "",src)+";\n}\n"
    for j in range(6):
        h = partner(s,j)
        text += f"""kernel void ax{s}_{j}(device float2 *g,uint id [[thread_position_in_grid]]) {{
    uint z=id/V;
"""
        for a in reversed(range(6)):
            if a!=j:
                base = "D" if a<j else "T"
                text += f"    uint d{a}=z%{base}; z/={base};\n"
        text += f"    uint d{j}=0, b={flat(range(6),'D','d','z')}*V+id%V, stride={(t+1)**(5-j)}u*V;\n"
        if s<2:
            terms = [("-" if ((a+2 if a else 3-s-h)+h)%2==0 else "")+
                     f"g[b+{a}u*stride]" for a in range(t)]
            text += "    g[b+T*stride]="+cm.tree(terms)+";\n"
        else:
            text += f"""    float2 pivot=g[b+T*stride];
    for (uint a=0;a<T;++a) g[b+a*stride]+=((point(a,2,{h})+{h})&1u)?pivot:-pivot;
"""
        text += "}\n"
    return text


def coordinates(free,fixed,m):
    return cm.unpack("id/V",free,m)+"".join(
        f"    uint p{j}=params[{a}];\n" for a,j in enumerate(fixed))


def star(s,omit,free,fixed,m):
    code = f"""kernel void star{s}_{omit}(device const float2 *g,device float2 *out,
        constant uint *params,uint id [[thread_position_in_grid]]) {{
{coordinates([j for j in free if j!=omit],fixed,m)}"""
    terms = []
    for i in range(27):
        if cover(i,s)!=omit:
            continue
        ax = axes(i,s)
        cond = " && ".join(f"p{j}!={s}" for j in ax)
        r,c = bs.block(NAME,i,s)
        addr = cm.index([f"digit(p{j},{partner(s,a)})" for a,j in enumerate(ax)],"D",f"{3*r+c}u")
        terms.append(f"(({cond})?g[{addr}*V+id%V]:float2(0))")
    return code+"    out[id]="+cm.tree(terms)+";\n}\n"


def multiply(k,free,fixed,m):
    names = [f"u{s}_{j}" for s in (0,1) for j in COVERS[s]]
    args = ",".join("device const float2 *"+name for name in names)
    code = f"""kernel void grid_product({args},device float2 *out,constant uint *params,
        uint tid [[thread_position_in_grid]]) {{
    uint lane=tid%32, id=tid/32*V;
{coordinates(free,fixed,m)}"""
    for s in range(3):
        # A point is live iff each slot has a row omitting all its exceptional labels.
        masks = [sum(1<<i for i,row in enumerate(ROWS) if row[s]>>j&1) for j in range(9)]
        test = "&".join(f"(p{j}=={s}?{mask}u:134217727u)" for j,mask in enumerate(masks))
        code += f"    uint live{s}={test};\n"
    code += "    bool neg=("+"+".join(f"p{j}" for j in range(9))+")&1u;\n"
    for a in range((k//8)**2):
        code += f"    float2 z{a}=0.0f;\n"
    code += "    if (live0 && live1 && live2) {\n"
    for s,key in enumerate("xy"):
        for a in range((k//8)**2):
            terms = [f"u{s}_{j}[{flat([p for p in free if p!=j])}*V+{a*32}u+lane]" for j in COVERS[s]]
            code += f"        float2 {key}{a}="+cm.tree(terms)+";\n"
    if k==8:
        code += "        z0=dot8(x0,y0,lane);\n"
    else:
        code += """        float2 a=dot8(x0+x3,y0+y3,lane), b=dot8(x2+x3,y0,lane);
        float2 c=dot8(x0,y1-y3,lane), d=dot8(x3,y2-y0,lane);
        float2 e=dot8(x0+x1,y3,lane), f=dot8(x2-x0,y0+y1,lane);
        float2 g=dot8(x1-x3,y2+y3,lane);
        z0=a+d-e+g; z1=c+e; z2=b+d; z3=a-b+c+f;
"""
    code += "    }\n"
    for a in range((k//8)**2):
        code += f"    out[id+{a*32}u+lane]=neg?-z{a}:z{a};\n"
    return code+"}\n"


def project(omit,free,m):
    assert omit in free
    rest = [j for j in free if j!=omit]
    return f"""kernel void project{omit}(device const float2 *src,device float2 *dst,
        uint id [[thread_position_in_grid]]) {{
{cm.unpack("id/V",rest,m)}
    uint p{omit}=0, b={flat(free)}*V+id%V;
    dst[id]={cm.tree(f"src[b+{j*m**(len(free)-1-free.index(omit))}u*V]" for j in range(m))};
}}
"""


def merge(i,free,fixed,t):
    ax = axes(i,2)
    omit = cover(i,2)
    rest = [a for a,p in enumerate(ax) if p in free]
    code = f"""kernel void merge{i}(device const float2 *src,device float2 *z,
        constant uint *params,uint id [[thread_position_in_grid]]) {{
{cm.unpack("id/V",rest,t+1,"d")}"""
    for a,j in enumerate(ax):
        h = partner(2,a)
        if j in fixed:
            code += f"    uint d{a}=digit(params[{fixed.index(j)}],{h});\n"
        else:
            code += f"    uint p{j}=point(d{a},2,{h});\n"
    extra = [j for j in free if j not in ax and j!=omit]
    r,c = bs.block(NAME,i,2)
    addr = flat(range(6),"D","d",f"{3*r+c}u")
    for j in extra:
        code += f"    uint p{j}=0;\n"
    reduced = [j for j in free if j!=omit]
    code += f"    uint b={flat(reduced)}*V+id%V;\n"
    strides = [(t+2)**(len(reduced)-1-reduced.index(j)) for j in extra]
    offsets = [sum(a*b for a,b in zip(p,strides)) for p in product(range(t+2),repeat=len(extra))]
    code += f"    z[{addr}*V+id%V]+="+cm.tree(f"src[b+{v}u*V]" for v in offsets)+";\n}\n"
    return code,(t+1)**len(rest)


def build(t,k):
    assert t in (2,4) and k in (8,16)
    bs.validate(NAME)
    m,d,v = t+2,t+1,k*k//2
    fixed = [8,0] if k==16 and t==4 else [8]
    free = [p for p in range(9) if p not in fixed]
    grid = m**len(free)
    code = cn.NATIVE+f"""
constant uint T={t},D={d},M={m},V={v};
inline uint point(uint i,uint s,uint h) {{return i==T?h:i==0?3-s-h:i+2;}}
inline uint digit(uint p,uint h) {{return p==h?T:p<3?0u:p-2;}}
kernel void clear_z(device float2 *z,uint id [[thread_position_in_grid]]) {{z[id]=0.0f;}}
"""
    plan = []
    space = dict.fromkeys("xyz",9*d**6*v*8)
    space["grid"] = grid*v*8
    def emit(name,threads,buffers,params=()):
        step = dict(name=name,threads=threads,buffers=buffers,source="nine.metal")
        if params:
            step["params"] = list(params)
        plan.append(step)
    def axis(s,j,key):
        emit(f"ax{s}_{j}",9*d**j*t**(5-j)*v,[key])
    for s,key in enumerate("xyz"):
        code += maps(t,k,s)
        if s!=2:
            emit(f"io{s}",9*t**6*v,["ab"[s],key])
            for a in range(6):
                axis(s,a,key)
    emit("clear_z",9*d**6*v,["z"])
    names = []
    for s in (0,1):
        for j in COVERS[s]:
            name = f"star{s}_{j}"
            names.append(name)
            code += star(s,j,free,fixed,m)
            space[name] = (grid if j in fixed else grid//m)*v*8
    code += multiply(k,free,fixed,m)
    lengths = []
    for j in COVERS[2]:
        code += project(j,free,m)
    for i in range(27):
        text,length = merge(i,free,fixed,t)
        code += text
        lengths.append(length)
    # Once the product has consumed both inputs, reuse a star for each projection.
    for params in product(range(m),repeat=len(fixed)):
        for s in (0,1):
            for j in COVERS[s]:
                name = f"star{s}_{j}"
                emit(name,space[name]//8,["xy"[s],name],params)
        emit("grid_product",grid*32,names+["grid"],params)
        for j in COVERS[2]:
            emit(f"project{j}",grid//m*v,["grid",names[0]])
            for i in range(27):
                if cover(i,2)==j and all(p not in axes(i,2) or a!=2 for p,a in zip(fixed,params)):
                    emit(f"merge{i}",lengths[i]*v,[names[0],"z"],params)
        if params[-1]==m-1:
            plan[-1]["split_after"] = True
    for a in reversed(range(6)):
        axis(2,a,"z")
    emit("io2",9*t**6*v,["z","out"])
    live = bs.maps(NAME,t)[0]
    info = dict(t=t,side=k,points=m**9,live=live,stages=len(plan),slices=m**len(fixed),
                products=live*512*(1 if k==8 else 7))
    return code,plan,space,info
