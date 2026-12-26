// Twenty ordinary blocks, each itself a k-by-k matrix. Each thread
// changes one fine coordinate. A warp reads 32 adjacent floats per block.
template<int op> __device__ void pass(const float* x, float* y, int k, float c, float d, float b0){
    const unsigned t=blockIdx.x*blockDim.x+threadIdx.x;
    const int n=20*k;
    if(t>=unsigned(n*k))return;
    const bool left=op==0 || op==2;
    const bool before=op==2 || op==3;
    const unsigned pos=left?t: (t/k)*n+t%k;
    const unsigned step=left?n*k:k;
    const float factor=(op==0 || op==3)?d:1.0f/d;
    float a[10], b[10], s=0;
    #pragma unroll
    for(int j=0;j<10;j++){
        a[j]=x[pos+j*step]*(before?factor:1.0f);
        b[j]=x[pos+(j+10)*step];
        if(op==2) b[j]-=b0*a[j];
        if(op==3) a[j]+=b0*b[j];
        s += left ? a[j]+b[j] : b[j]-a[j];
    }
    s *= (op==0 || op==3)?c:-c;
    #pragma unroll
    for(int j=0;j<10;j++){
        float u=a[j]+(left?-s:s), v=b[j]+s;
        if(op==0) v+=b0*u;
        if(op==1) u-=b0*v;
        y[pos+j*step]=u*(before?1.0f:factor);
        y[pos+(j+10)*step]=v;
    }
}
#define MAP(i) extern "C" __global__ void map##i(const float* x,float* y,int k,float c,float d,float b0){pass<i>(x,y,k,c,d,b0);}
MAP(0) // H X
MAP(1) // X H^-1
MAP(2) // H^-1 X
MAP(3) // X H
