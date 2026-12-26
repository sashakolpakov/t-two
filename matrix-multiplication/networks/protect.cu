// Estimate the Frobenius norms per inner half using coalesced loads.
// First stage returns four small vectors. Partial sums use FP64.
extern "C" __global__ void moments(const float *a, const float *b, int n, double *partial) {
    const int block=blockIdx.x, group=blockIdx.y;
    int v=threadIdx.x;
    __shared__ double tile[256];
    const float *x=group<2?a:b;
    const int total=n*n/2;
    double sum=0;
    for(int i=block*256+v;i<total;i+=gridDim.x*256){
        int j=group<2? i+(i/(n/2)+group)*(n/2):i+(group-2)*total;
        double y=x[j]; sum+=y*y;
    }
    tile[v]=sum;
    __syncthreads();
    for(int step=128;step;step/=2){
        if(v<step)tile[v]+=tile[v+step];
        __syncthreads();
    }
    if(!v)partial[group*gridDim.x+block]=tile[0];
}
extern "C" __global__ void balance(const double* sums,float* d) {
    int j=threadIdx.x;
    double a=sums[j], b=sums[j+2];
    int e=(a>0 && b>0)?__double2int_rn(0.25*log2(b/a)):0;
    d[j]=ldexpf(1.0f,max(-30,min(30,e)));
}
// Sign and scale are applied as part of the loads and stores. stage 0 for
// A, 1 for B, 2 for C. Signs have one entry per scalar index.
template<int stage> __device__ void stabilized(const float* x,float* y,int k,
        const float* signs,const float* d){
    const int lane=threadIdx.x%8,q=threadIdx.x/8;
    const int n=k*20,along=n*k;
    const int i=blockIdx.x/(k/8), j=blockIdx.x%(k/8)*8+lane;
    const unsigned fine=i*n+j;
    __shared__ float tile[20][21][8];
    float a[10],b[10],sum=0;
    const float *left=stage==1?signs+n:signs, *right=stage==0?signs+n:signs+2*n;
    #pragma unroll
    for(int l=0;l<10;l++){
        a[l]=x[fine+q*k+l*along];
        b[l]=x[fine+q*k+(l+10)*along];
        if(stage==2){
            a[l]*=0.5f; b[l]-=0.125f*a[l];
        }else{
            float u=right[j+q*k];
            if(stage==0)u*=d[q>=10];
            a[l]*=u*left[i+l*k]*(stage==1?1.0f/d[0]:1.0f);
            b[l]*=u*left[i+(l+10)*k]*(stage==1?1.0f/d[1]:1.0f);
        }
        sum+=a[l]+b[l];
    }
    sum*=stage==2?-0.0625f:0.0625f;
    #pragma unroll
    for(int l=0;l<10;l++){
        float u=a[l]-sum,v=b[l]+sum;
        tile[l][q][lane]=stage==2?u:u*2.0f;
        tile[l+10][q][lane]=stage==2?v:v+0.125f*u;
    }
    __syncthreads();
    sum=0;
    #pragma unroll
    for(int l=0;l<10;l++){
        a[l]=tile[q][l][lane];
        b[l]=tile[q][l+10][lane];
        if(stage==2)a[l]=2.0f*a[l]+0.125f*b[l];
        sum+=b[l]-a[l];
    }
    sum*=stage==2?0.0625f:-0.0625f;
    #pragma unroll
    for(int l=0;l<10;l++){
        float u=a[l]+sum,v=b[l]+sum;
        y[fine+q*along+l*k]=stage==2?u*left[i+q*k]*right[j+l*k]:0.5f*(u-0.125f*v);
        y[fine+q*along+(l+10)*k]=stage==2?v*left[i+q*k]*right[j+(l+10)*k]:v;
    }
}
#define STAGE(s) extern "C" __global__ void run##s(const float* x,float* y,int k,const float* signs,const float*d){stabilized<s>(x,y,k,signs,d);}
STAGE(0)
STAGE(1)
STAGE(2)
