"""Compare direct and seven-accumulator SIMD GEMM on packed 8x8 matrices."""
import cycle_native as cn
import blocked_bench as bb
import tile_maps as tm

HEADER = cn.NATIVE + """
inline void mac(thread float2 &z,float2 a,float2 b) {
    simdgroup_float8x8 x, y, v;
    x.thread_elements()[0]=a.x; x.thread_elements()[1]=a.y;
    y.thread_elements()[0]=b.x; y.thread_elements()[1]=b.y;
    v.thread_elements()[0]=z.x; v.thread_elements()[1]=z.y;
    simdgroup_multiply_accumulate(v,x,y,v);
    z=float2(v.thread_elements()[0],v.thread_elements()[1]);
}
"""


class Vec:
    def __init__(self,lines,name):
        self.lines,self.name = lines,name

    def emit(self,sign,other):
        name = f"w{len(self.lines)}"
        self.lines.append(f"float2 {name}={self.name}{sign}{other.name};")
        return Vec(self.lines,name)

    def __add__(self,other):
        return self.emit("+",other)

    def __sub__(self,other):
        return self.emit("-",other)


def kernel(n,batch,mode,u,v,unroll=2,cluster=2,layout=0):
    """One simdgroup does 16u by 16v. With 256 threads there are eight groups."""
    assert mode in ("d","s","w")
    assert layout in range(4) and u>0 and v>0 and cluster>0 and unroll>0
    h = n//16
    cluster = min(cluster,h//v)
    assert 16*h==n and h%u==h%v==0 and (h//v)%cluster==0
    t = n//8
    code = [HEADER,f"""kernel void leaf(device const float2 *x,device const float2 *y,
        device float2 *z,uint id [[thread_position_in_grid]]) {{
    uint g=id/32, lane=id%32;
    uint off=g/{h*h//(u*v)}*{n*n//2}+lane;
    g%={h*h//(u*v)};
    uint row=(g/{cluster})%{h//u}*{2*u}, col=(g%{cluster}+g/{cluster*h//u}*{cluster})*{2*v};
    x+=off+row*32; y+=off+col*32; z+=off+(row*{t}+col)*32;"""]
    if layout in (1,2):
        code[-1] = code[-1].replace("x+=off+row*32",f"x+=off+row*{t}*32")
    if layout>=2:
        code[-1] = code[-1].replace("device const float2","device const float4")
        code[-1] = code[-1].replace("x+=off","x+=(off+lane)/2").replace(
            "y+=off","y+=(off+lane)/2").replace("*32; y+=","*16; y+=").replace("*32; z+=","*16; z+=")
        if layout==3:
            code[-1] = code[-1].replace("row*16; y+=","row*32; y+=")
    put = code.append
    acc = {}
    for i in range(u):
        for j in range(v):
            for r in range(4 if mode=="d" else 7):
                name = f"p{i}_{j}_{r}"
                acc[i,j,r] = Vec(code,name)
                put(f"float2 {name}=0.0f;")
    put(f"#pragma unroll {unroll}")
    put(f"for (uint k=0; k<{t}; k+=2) {{")
    def read(side,i):
        offset = "x" if side==0 else "y"
        def load(r,c):
            a,b = ((r,c) if side==0 else (c,r))
            name = f"{offset}{i}_{r}{c}"
            if layout>=2:
                if not c:
                    pos = (f"(k+{(i*2+r)*t})" if side==0 and layout==2 else
                           f"(k*{t}+{r*t+i*2})" if side==1 else f"(k*{t}+{(i*2+r)*2})")
                    put(f"float4 {name}p={offset}[{pos}*16];")
                put(f"float2 {name}={offset}{i}_{r}0p.{'xy' if not c else 'zw'};")
            elif side==0 and layout==1:
                put(f"float2 {name}={offset}[(k+{b+(i*2+a)*t})*32];")
            else:
                put(f"float2 {name}={offset}[(k*{t}+{b*t+i*2+a})*32];")
            return Vec(code,name)
        p = [load(*divmod(r,2)) for r in range(4)]
        if mode=="d":
            return p
        if mode=="s":
            return (bb.left,bb.right)[side](*p)
        return (tm.left_inner,tm.right_inner)[side](*(tm.left,tm.right)[side](*p))
    a = [read(0,i) for i in range(u)]
    b = [read(1,j) for j in range(v)]
    def mac(k,x,y):
        put(f"mac({acc[k].name},{x.name},{y.name});")
    for i in range(u):
        for j in range(v):
            if mode=="d":
                for k in range(2):
                    for r in range(4):
                        mac((i,j,r),a[i][r//2*2+k],b[j][2*k+r%2])
            else:
                for r in range(7):
                    mac((i,j,r),a[i][r],b[j][r])
    put("}")
    for i in range(u):
        for j in range(v):
            raw = [acc[i,j,r] for r in range(4 if mode=="d" else 7)]
            if mode=="s":
                raw = bb.combine(*raw)
            elif mode=="w":
                raw = tm.restore(*tm.reduce_inner(*raw))
            for r,e in enumerate(raw):
                put(f"z[{((2*i+r//2)*t+2*j+r%2)*32}]={e.name};")
    put("}")
    return "\n".join(code),dict(name="leaf",source="leaf.metal",threads=batch*h*h//(u*v)*32,
                                  buffers=["x","y","z"])
