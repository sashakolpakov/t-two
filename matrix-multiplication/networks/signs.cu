extern "C" __global__ void sign_both(const float *x,float *y,const float *r,const float *s,int n){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<n*n)y[k]=x[k]*(r[k/n]*s[k%n]);
}
