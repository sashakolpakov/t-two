// Two factored trace tensors applied to three real projections of complex GEMM.
#include <metal_stdlib>
using namespace metal;
constant uint D=K*K, T=1024*D;
typedef float2 Real; // high and low float

inline Real norm2(float h,float l) {
    float s=h+l;
    return Real(s,l-(s-h));
}
inline Real plus2(Real a,Real b) {
    float s=a.x+b.x, t=s-a.x;
    float e=(a.x-(s-t))+(b.x-t);
    return norm2(s,e+(a.y+b.y));
}
inline Real times2(Real a,Real b) {
    float p=a.x*b.x, e=fma(a.x,b.x,-p);
    e=fma(a.y,b.y,e);
    e=fma(a.x,b.y,e);
    return norm2(p,fma(a.y,b.x,e));
}
inline Real scale2(Real a,Real b) {
    if (b.y==0 && abs(b.x)==1) return b.x==1 ? a : -a;
    return times2(a,b);
}
inline Real weight(device const uint *m,uint p) {
    return Real(as_type<float>(m[p+1]),as_type<float>(m[p+2]));
}
inline Real sparse(device const Real *a,device const uint *m,uint r,uint pos,uint stride) {
    uint p=m[r],end=m[r+1];
    if (p==end) return Real(0);
    Real x=scale2(a[m[p]*stride+pos],weight(m,p));
    for (p+=3;p<end;p+=3) x=plus2(x,scale2(a[m[p]*stride+pos],weight(m,p)));
    return x;
}
inline uint tr32(uint j) {return j/32+32*(j%32);}
inline uint position(uint outer,uint pos) {
    uint ii=(pos/D)/32, jj=(pos/D)%32;
    uint row=(32*(outer/32)+ii)*K+(pos%D)/K;
    uint col=(32*(outer%32)+jj)*K+pos%K;
    return row*1024*K+col;
}
// Basis (1,zeta), zeta=(-1+i sqrt(3))/2. Compute X+Y/sqrt(3),
// 2Y/sqrt(3) and X-Y/sqrt(3) for the contractions P,Q,S respectively.
inline Real project(float2 z,uint plane) {
    Real h=times2(Real(z.y,0),Real(INVSQRT3_H,INVSQRT3_L));
    if (plane==1) return 2*h;
    return plus2(Real(z.x,0),plane==0 ? h : -h);
}
kernel void lift(device const float2 *a,device const uint *m,device Real *out,
                 constant uint &plane,uint gid [[thread_position_in_grid]]) {
    uint r=gid/T,pos=gid%T;
    Real x=0;
    for (uint h=m[r];h<m[r+1];h+=3)
        x=plus2(x,scale2(project(a[position(m[h],pos)],plane),weight(m,h)));
    out[gid]=x;
}
kernel void map_one(device const Real *a,device const uint *m,device Real *out,
                    constant uint &stride,uint gid [[thread_position_in_grid]]) {
    out[gid]=sparse(a,m,gid/stride,gid%stride,stride);
}
kernel void expand(device const Real *a,device const Real *b,
                   device const uint *u,device const uint *v,device Real *x,device Real *y,
                   constant uint2 &args,uint gid [[thread_position_in_grid]]) {
    uint batch=args.y,outer=args.x+gid%batch,pos=gid/batch;
    x[gid]=sparse(a,u,outer,pos,T);
    y[gid]=sparse(b,v,outer,pos,T);
}
kernel void map_two(device const Real *a,device const Real *b,
                    device const uint *u,device const uint *v,device Real *x,device Real *y,
                    constant uint &stride,uint gid [[thread_position_in_grid]]) {
    uint row=gid/stride,pos=gid%stride;
    x[gid]=sparse(a,u,row,pos,stride);
    y[gid]=sparse(b,v,row,pos,stride);
}

// Fuse final sums with the product. One work item owns a whole real tile.
struct Tile { Real x[D]; };
inline Tile loadtile(device const Real *a,device const uint *m,uint r,uint batch,uint lane) {
    Tile x={};
    for (uint p=m[r],end=m[r+1];p<end;p+=3) {
        Real w=weight(m,p);
        uint start=m[p]*D*batch+lane;
        for (uint j=0;j<D;j++) {
            Real t=scale2(a[start+j*batch],w);
            x.x[j]=(p==m[r]) ? t : plus2(x.x[j],t);
        }
    }
    return x;
}
kernel void products(device const Real *a,device const Real *b,
                     device const uint *u,device const uint *v,device Real *out,
                     constant uint &batch,uint gid [[thread_position_in_grid]]) {
    uint r=gid/batch, lane=gid%batch;
    Tile x=loadtile(a,u,r,batch,lane),y=loadtile(b,v,r,batch,lane);
    for (uint i=0;i<K;i++) for (uint j=0;j<K;j++) {
        Real s=times2(x.x[i*K],y.x[j]);
        for (uint t=1;t<K;t++) s=plus2(s,times2(x.x[i*K+t],y.x[t*K+j]));
        out[(r*D+i*K+j)*batch+lane]=s;
    }
}

// A trace coordinate (j,i) yields the product at (i,j) at each level.
kernel void inner_out(device const Real *a,device const uint *m,device Real *out,
                      constant uint &batch,uint gid [[thread_position_in_grid]]) {
    uint row=(gid%T)/D, inner=gid%D, lane=gid/T;
    out[gid]=sparse(a,m,tr32(row),inner*batch+lane,D*batch);
}
kernel void scatter_sum(device const Real *x,device const uint *table,device Real *sum,
                        constant uint &offset,uint gid [[thread_position_in_grid]]) {
    // One thread per active destination and spatial position. Each batch
    // is a serial update. The first touch initializes each destination.
    uint h=offset+4*(gid/T), pos=gid%T;
    uint dest=table[h]*T+pos, start=table[h+1], end=table[h+2];
    Real value=table[h+3] ? sum[dest] : Real(0);
    for (uint p=start;p<end;p+=3)
        value=plus2(value,scale2(x[table[p]*T+pos],weight(table,p)));
    sum[dest]=value;
}
kernel void finish(device const Real *x,device const uint *m,device float2 *out,
                   constant uint &plane,uint gid [[thread_position_in_grid]]) {
    uint r=gid/T, pos=gid%T;
    Real v=sparse(x,m,r,pos,T);
    uint index=position(tr32(r),pos);
    if (plane==0) {
        out[index]=v;
    } else if (plane==1) {
        Real p=out[index];
        out[index]=float2(plus2(p,-v).x,p.x);
    } else {
        float2 saved=out[index];
        Real w=plus2(Real(saved.y,0),-v);
        out[index]=float2(plus2(Real(saved.x,0),-0.5f*w).x,
                          times2(w,Real(SQRT3HALF_H,SQRT3HALF_L)).x);
    }
}
