// Compiled with G (test groups), T (samples per threadgroup) and MAX_TERMS.
// The four input lanes hold two successive encoded scalars. Read the exact
// same per-path inputs as the 16-lane comparison in path_sections.py.
#include <metal_stdlib>
using namespace metal;

struct Pure { float2 row[4], col[4]; };

inline float3 lo(float4 v) { return float3(v.xy,v.x-v.y); }
inline float3 hi(float4 v) { return float3(v.zw,v.z-v.w); }
inline float2 pull(float3 p) { return p.xx-p.yz; }

inline float2 correction(device const float4 *x) {
    float4 a=x[0], b=x[1];
    return pull(fma(lo(a),hi(a),lo(b)*hi(b)));
}

// One work item produces each pair of correction vectors. The test owner
// reads the two vectors from the same shared scratch for every signed term.
kernel void mixed(device const float4 *ab, constant short4 *table, device float2 *out,
                  constant uint2 &param, uint s [[threadgroup_position_in_grid]],
                  uint lane [[thread_index_in_threadgroup]]) {
    threadgroup Pure scratch[G*T];
    uint g=lane/T, i=lane%T;
    uint start=param.x+16*G*(s*T+i);
    if (g<G) {
        for (uint r=0;r<4;r++) {
            device const float4 *base=ab+start+16*g+4*r;
            scratch[lane].row[r]=correction(base);
            scratch[lane].col[r]=correction(base+2);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g>=G) return;
    float3 acc[4][4]={};
    Pure adj={};
    for (uint l=0;l<MAX_TERMS;l++) {
        short4 t=table[param.y+g*MAX_TERMS+l];
        if (t.w==0) break;
        device const float4 *x=ab+start+16*t.x, *y=ab+start+16*t.y+2;
        for (uint r=0;r<4;r++) {
            float2 v=scratch[t.x*T+i].row[r], w=scratch[t.y*T+i].col[r];
            adj.row[r]+=(t.w<0 ? -v:v);
            adj.col[r]+=(t.w<0 ? -w:w);
        }
        for (uint h=0;h<2;h++) {
            float3 b[4], c[4];
            for (uint j=0;j<4;j++) {
                float4 q=y[4*j+h];
                if (t.z<0) q=-q;
                b[j]=hi(q); c[j]=lo(q);
            }
            for (uint r=0;r<4;r++) {
                float4 p=x[4*r+h];
                for (uint j=0;j<4;j++) {
                    float3 u=lo(p)+b[j], v=hi(p)+c[j];
                    acc[r][j]=fma((t.w<0 ? -u:u),v,acc[r][j]);
                }
            }
        }
    }
    for (uint r=0;r<4;r++) {
        for (uint j=0;j<4;j++)
            out[start+16*g+4*r+j]=pull(acc[r][j])-adj.row[r]-adj.col[j];
    }
}

kernel void plain(device const float4 *ab, constant short4 *table, device float2 *out,
                  constant uint2 &param, uint s [[threadgroup_position_in_grid]],
                  uint lane [[thread_index_in_threadgroup]]) {
    uint g=lane/T, i=lane%T;
    if (g>=G) return;
    uint start=param.x+16*G*(s*T+i);
    float3 acc[4][4]={};
    for (uint l=0;l<MAX_TERMS;l++) {
        short4 t=table[param.y+g*MAX_TERMS+l];
        if (t.w==0) break;
        device const float4 *x=ab+start+16*t.x, *y=ab+start+16*t.y+2;
        for (uint h=0;h<2;h++) {
            float3 b[4], c[4];
            for (uint j=0;j<4;j++) {
                float4 q=y[4*j+h];
                if (t.z!=t.w) q=-q;
                b[j]=lo(q); c[j]=hi(q);
            }
            for (uint r=0;r<4;r++) {
                float4 p=x[4*r+h];
                for (uint j=0;j<4;j++)
                    acc[r][j]=fma(hi(p),c[j],fma(lo(p),b[j],acc[r][j]));
            }
        }
    }
    for (uint r=0;r<4;r++) {
        for (uint j=0;j<4;j++) out[start+16*g+4*r+j]=pull(acc[r][j]);
    }
}
