// MPS multiplies the three packed real matrices as one batch.
// The coordinate transforms and the final stores are on the same GPU clock.
#include <metal_stdlib>
using namespace metal;

inline void pack3(float2 z,device float *dst,uint i,uint count,bool gauss) {
    const float h=z.y*0.5773502691896258f;
    dst[i]=gauss ? z.x : z.x+h;
    dst[i+count]=gauss ? z.y : 2*h;
    dst[i+2*count]=gauss ? z.x+z.y : z.x-h;
}

kernel void encode(device const float2 *a,device const float2 *b,
                   device float *x,device float *y,constant uint2 &args,
                   uint gid [[thread_position_in_grid]]) {
    pack3(a[gid],x,gid,args.x,args.y!=0);
    pack3(b[gid],y,gid,args.x,args.y!=0);
}

kernel void decode(device const float *z,device float2 *out,constant uint2 &args,
                   uint gid [[thread_position_in_grid]]) {
    float p=z[gid],q=z[gid+args.x],r=z[gid+2*args.x];
    float u=p-q,v=p-r;
    out[gid]=args.y ? float2(u,r-p-q) : float2(u-0.5f*v,0.8660254037844386f*v);
}
