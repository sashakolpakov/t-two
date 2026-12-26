#include <metal_stdlib>
using namespace metal;

// A point is a row-major 4 x 4 tile. Table addresses are in 32-bit words.
kernel void reorder(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                    device const int *table [[buffer(2)]], constant uint *p [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    uint address = table[p[0]+i/16];
    uint j = (address/512*4 + (i/4)%4)*2048 + (address%512)*4 + i%4;
    if (p[1]) y[j]=x[i];
    else y[i]=x[j];
}

kernel void linear_map(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                       device const int *table [[buffer(2)]], constant uint *p [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    uint lo=table[p[0]+i/16], hi=table[p[0]+i/16+1];
    float sum=0;
    for (uint j=lo;j<hi;j++) {
        int key=table[p[1]+j];
        float v=x[(abs(key)-1)*16+i%16];
        if (key<0) v=-v;
        if (p[2]) {
            float scale=as_type<float>(table[p[2]+j]);
            if (scale!=1.0f) v*=scale;
        }
        if (j==lo) sum=v;
        else sum+=v;
    }
    y[p[3]*16+i]=sum;
}

kernel void join_pair(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                      device const int *table [[buffer(2)]], constant uint *p [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    uint j=p[0]+2*(i/16);
    uint a=table[j], b=table[j+1];
    float v=x[((a?a:b)-1)*16+i%16];
    if(a && b) v+=x[(b-1)*16+i%16];
    y[i]=v;
}

kernel void tile_product(device const float *x [[buffer(0)]], device const float *y [[buffer(1)]],
                         device float *z [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint row=(i/4)*4, col=(i/16)*16+i%4;
    float sum=x[row]*y[col];
    for (uint k=1;k<4;k++) sum+=x[row+k]*y[col+4*k];
    z[i]=sum;
}
