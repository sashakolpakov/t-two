// Ordinary first-axis triangle sections after the second map. One block is
// a 4 x 4 matrix over the two real coordinates of the three-point algebra.
// The low four index bits are a translation of the entire directed triangle.
#include <metal_stdlib>
using namespace metal;

constant uint P = 70*16, E = 15*16, N = P+2*E;

struct Pair { float4 a, b; };
struct Tile { Pair row[4]; };

inline uint at(uint i, uint r) {
    return (i & ~15u)*4 + 16*r + (i & 15);
}

inline Tile read4(device const Pair *x, uint i) {
    Tile a;
    for (uint j=0; j<4; j++) a.row[j]=x[at(i,j)];
    return a;
}

inline void write4(device Pair *out, uint i, Tile x) {
    for (uint j=0; j<4; j++) out[at(i,j)]=x.row[j];
}

inline Tile sum4(Tile u, Tile v) {
    for (uint j=0; j<4; j++) {
        u.row[j].a+=v.row[j].a;
        u.row[j].b+=v.row[j].b;
    }
    return u;
}

inline Tile diff4(Tile u, Tile v) {
    for (uint j=0; j<4; j++) {
        u.row[j].a-=v.row[j].a;
        u.row[j].b-=v.row[j].b;
    }
    return u;
}

inline Tile signed4(Tile u, uint section) {
    if (section&1) {
        for (uint j=0; j<4; j++) {
            u.row[j].a=-u.row[j].a;
            u.row[j].b=-u.row[j].b;
        }
    }
    return u;
}

inline Tile combine(device const Pair *x, uint d, uint e, Tile pure) {
    return diff4(sum4(read4(x,P+d),read4(x,P+E+e)),pure);
}

// Same contraction in all variants. Both output accumulators start at ac.
inline Tile product4(Tile x, Tile y) {
    Tile z;
    float4 dy[4];
    for (uint k=0;k<4;k++) dy[k]=y.row[k].a-y.row[k].b;
    for (uint i=0;i<4;i++) {
        float4 a=x.row[i].a, b=x.row[i].b;
        float4 p=float4(a[0])*y.row[0].a;
        for (uint k=1;k<4;k++) p=fma(float4(a[k]),y.row[k].a,p);
        float4 u=p, v=p;
        for (uint k=0;k<4;k++) {
            u=fma(float4(-b[k]),y.row[k].b,u);
            v=fma(float4(b[k]-a[k]),dy[k],v);
        }
        z.row[i]=Pair{u,v};
    }
    return z;
}

inline void forms(device const Pair *a, device const Pair *b, constant ushort4 *dirs,
                  uint gid, thread Tile &x, thread Tile &y) {
    uint s=gid/(4*P), p=gid%P, j=(gid/P)%4;
    a+=s*4*N; b+=s*4*N;
    x=read4(a,p); y=read4(b,p);
    if (j<3) {
        ushort4 e=dirs[p/16] ^ ushort4(ushort(p%16));
        uint prev=e[(j+2)%3];
        x=combine(a,prev,e[j],x);
        y=combine(b,e[(j+1)%3],prev,y);
    }
}

kernel void expand(device const Pair *a, device const Pair *b, constant ushort4 *dirs,
                   device Pair *x, device Pair *y, uint gid [[thread_position_in_grid]]) {
    Tile u,v;
    forms(a,b,dirs,gid,u,v);
    write4(x,gid,u); write4(y,gid,v);
}

kernel void tiles(device const Pair *x, device const Pair *y, device Pair *z,
                  uint gid [[thread_position_in_grid]]) {
    write4(z,gid,product4(read4(x,gid),read4(y,gid)));
}

kernel void fuse(device const Pair *a, device const Pair *b, constant ushort4 *dirs,
                 device Pair *z, uint gid [[thread_position_in_grid]]) {
    Tile u,v;
    forms(a,b,dirs,gid,u,v);
    write4(z,gid,product4(u,v));
}

// One work item handles the pure term and all three differences.
// Keep the pure result private until all its subtractions are complete.
kernel void cycle4(device const Pair *a, device const Pair *b, constant ushort4 *dirs,
                   device Pair *z, device Pair *out, uint gid [[thread_position_in_grid]]) {
    uint s=gid/P, p=gid%P;
    a+=s*4*N; b+=s*4*N;
    Tile x=read4(a,p), y=read4(b,p), h=product4(x,y);
    ushort4 e=dirs[p/16] ^ ushort4(ushort(p%16));
    for (uint j=0; j<3; j++) {
        uint prev=e[(j+2)%3];
        Tile m=product4(combine(a,prev,e[j],x),combine(b,e[(j+1)%3],prev,y));
        write4(z,s*4*P+j*P+p,m);
        h=diff4(h,m);
    }
    write4(out,s*N+p,signed4(h,s));
}

kernel void gather(device const Pair *z, constant ushort4 *routes, device Pair *out,
                   constant uint &width, uint gid [[thread_position_in_grid]]) {
    uint s=gid/width, i=gid%width;
    z+=s*16*P; out+=s*4*N;
    if (i<2*E) {
        Tile acc={};
        for (uint t=0;t<14;t++) {
            ushort4 r=routes[15*t+(i%E)/16];
            Tile v=read4(z,r[i/E]^(i%16));
            acc=t ? sum4(acc,v) : v;
        }
        write4(out,P+i,signed4(acc,s));
    } else {
        uint p=i-2*E;
        Tile h=read4(z,3*P+p);
        for (uint j=0;j<3;j++) h=diff4(h,read4(z,j*P+p));
        write4(out,p,signed4(h,s));
    }
}

// One threadgroup owns an entire section. Each round permutes all 240
// directed edges. A second barrier protects the shared array on reuse.
kernel void parallel14(device const Pair *a, device const Pair *b, constant ushort4 *routes,
                       device Pair *out, uint s [[threadgroup_position_in_grid]],
                       uint i [[thread_index_in_threadgroup]]) {
    threadgroup Pair scratch[4*240];
    a+=s*4*N; b+=s*4*N; out+=s*4*N;
    Tile d={}, e={};
    for (uint t=0;t<14;t++) {
        ushort4 u=routes[15*t+min(i/16,14u)] ^ ushort4(ushort(i%16));
        uint prev=u.z, next=u.w, p=u.x%P;
        Tile m={};
        if (i<E) {
            m=product4(combine(a,prev,i,read4(a,p)),combine(b,next,prev,read4(b,p)));
            for (uint j=0;j<4;j++) scratch[at(i,j)]=m.row[j];
            d=t ? sum4(d,m) : m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i<E) {
            Tile v;
            for (uint j=0;j<4;j++) v.row[j]=scratch[at(prev,j)];
            e=t ? sum4(e,v) : v;
            if (u.x<P) {
                Tile n;
                for (uint j=0;j<4;j++) n.row[j]=scratch[at(next,j)];
                Tile h=product4(read4(a,p),read4(b,p));
                h=diff4(diff4(diff4(h,m),n),v);
                write4(out,p,signed4(h,s));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (i<E) {
        write4(out,P+i,signed4(d,s));
        write4(out,P+E+i,signed4(e,s));
    }
}
