// One CTA per (fine row, group of eight fine columns).
// Each pass handles a full row or column of twenty coarse indices.
// Pad the second shared axis to keep adjacent groups on separate banks.
template<bool inv> __device__ void conjugate(const float* x, float* y, int k){
    const int tid=threadIdx.x, lane=tid%8, q=tid/8;
    const int n=20*k, along=k*n;
    const unsigned fine=blockIdx.x/(k/8)*n+blockIdx.x%(k/8)*8+lane;
    __shared__ float tile[20][21][8];
    float a[10], b[10], sum=0;
    #pragma unroll
    for(int j=0;j<10;j++){
        a[j]=x[fine+q*k+j*along];
        b[j]=x[fine+q*k+(j+10)*along];
        if(inv){a[j]*=0.5f; b[j]-=0.125f*a[j];}
        sum+=a[j]+b[j];
    }
    sum*=inv?-0.0625f:0.0625f;
    #pragma unroll
    for(int j=0;j<10;j++){
        float u=a[j]-sum,v=b[j]+sum;
        tile[j][q][lane]=inv?u:u*2.0f;
        tile[j+10][q][lane]=inv?v:v+0.125f*u;
    }
    __syncthreads();
    sum=0;
    #pragma unroll
    for(int j=0;j<10;j++){
        a[j]=tile[q][j][lane];
        b[j]=tile[q][j+10][lane];
        if(inv)a[j]=2.0f*a[j]+0.125f*b[j];
        sum+=b[j]-a[j];
    }
    sum*=inv?0.0625f:-0.0625f;
    #pragma unroll
    for(int j=0;j<10;j++){
        float u=a[j]+sum,v=b[j]+sum;
        y[fine+q*along+j*k]=inv?u:0.5f*(u-0.125f*v);
        y[fine+q*along+(j+10)*k]=v;
    }
}
extern "C" __global__ void forward(const float*x,float*y,int k){conjugate<false>(x,y,k);}
extern "C" __global__ void back(const float*x,float*y,int k){conjugate<true>(x,y,k);}
