extern "C" __global__ void equilibrate(const float *a, const float *b,
                                       float *x, float *y, const float *d, int n){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<n*n){
        x[k]=a[k]*d[k%n>=n/2];
        y[k]=b[k]/d[k>=n*n/2];
    }
}
