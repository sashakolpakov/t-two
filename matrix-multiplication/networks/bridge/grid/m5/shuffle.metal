#include <metal_stdlib>
using namespace metal;

inline float operand(device const float *x, device const int *table,
                     uint pos, uint i) {
    uint j=pos+2*(i/16);
    uint a=table[j], b=table[j+1];
    float v=x[((a?a:b)-1)*16+i%16];
    if(a && b) v+=x[(b-1)*16+i%16];
    return v;
}

// A 32-lane SIMD group holds two independent 4x4 products. If the
// dispatch ends in 16 lanes, every requested source is in the low half.
kernel void fused_product(device const float *a [[buffer(0)]],
                          device const float *b [[buffer(1)]],
                          device float *z [[buffer(2)]],
                          device const int *table [[buffer(3)]],
                          constant uint *p [[buffer(4)]],
                          uint i [[thread_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    float x=operand(a,table,p[0],i);
    float y=operand(b,table,p[1],i);
    uint row=(lane/4)*4, col=(lane/16)*16+lane%4;
    float sum=simd_shuffle(x,ushort(row))*simd_shuffle(y,ushort(col));
    for (uint k=1;k<4;k++)
        sum+=simd_shuffle(x,ushort(row+k))*simd_shuffle(y,ushort(col+4*k));
    z[i]=sum;
}
