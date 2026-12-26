// point index fits signed 32 bits under the plan size guards.
extern "C" __global__ void axis_map(const float *x,float *y,const float *coeff,
    int nt,int inner,int t,int adj){
    int u=blockIdx.x*blockDim.x+threadIdx.x;
    if(u>=nt)return;
    int nc=t+adj, nr=t+1-adj;
    int outer=u/inner, i=outer%nr;
    int first=(outer/nr)*nc*inner+u%inner;
    float v=0;
    for(int j=0;j<nc;j++){
        const float w=coeff[i*nc+j];
        if(w!=0)v+=w*x[first+j*inner];
    }
    y[u]=v;
}
extern "C" __global__ void encode(const float *x,float *y,const int *idx,int kk){
    const int u=blockIdx.x*blockDim.x+threadIdx.x;
    const int first=8*(u/kk), k=u%kk;
    float v=0;
    #pragma unroll
    for(int l=0;l<8;l++){
        int j=idx[first+l];
        if(j){float a=x[(abs(j)-1)*kk+k]; v+=j>0?a:-a;}
    }
    y[u]=v;
}
extern "C" __global__ void collect(const float *x,float *y,const int *starts,
    const int *idx,const float *weight,int kk){
    const int u=blockIdx.x*blockDim.x+threadIdx.x;
    const int row=u/kk,k=u%kk;
    float v=0;
    for(int l=starts[row];l<starts[row+1];l++){
        const int j=idx[l];
        v+=weight[l]*x[j*kk+k];
    }
    y[u]=v;
}
extern "C" __global__ void s1(const float *a,const float *b,float *x,float *y,int k){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int l=i+i/k*k, h=2*k*k;
    float p=a[l], q=a[l+k], r=a[l+h], s=a[l+h+k];
    float u=b[l], v=b[l+k], w=b[l+h], z=b[l+h+k];
    x[i]=p+s;    y[i]=u+z;
    x[i+=k*k]=r+s; y[i]=u;
    x[i+=k*k]=p;   y[i]=v-z;
    x[i+=k*k]=s;   y[i]=w-u;
    x[i+=k*k]=p+q; y[i]=z;
    x[i+=k*k]=r-p; y[i]=u+v;
    x[i+=k*k]=q-s; y[i]=w+z;
}
extern "C" __global__ void finish(const float *x,float *y,int k){
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    int l=p+p/k*k,h=2*k*k;
    float a=x[p],b=x[p+k*k],c=x[p+2*k*k],d=x[p+3*k*k];
    float e=x[p+4*k*k],f=x[p+5*k*k],g=x[p+6*k*k];
    y[l]=a+d-e+g; y[l+k]=c+e; y[l+h]=b+d; y[l+h+k]=a+c-b+f;
}
