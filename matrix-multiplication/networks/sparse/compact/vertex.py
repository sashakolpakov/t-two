"""A single signed rectangular 2x2 split for each pair of incident block edges."""
import sys
from pathlib import Path
from random import Random
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bsr_cuda as bsr
Q=16


def indices(seed):
    rng=Random(seed)
    row,inner,col=(rng.sample(range(Q),Q) for _ in range(3))
    left,right,dest,groups=bsr.geometry(Q,seed)
    index=[]
    for i,h in enumerate(inner):
        index.append([left.index((row[i],h)),left.index((row[i-1],h)),
                      right.index((h,col[i])),right.index((h,col[(i+1)%Q])),
                      dest.index((row[i],col[i])),dest.index((row[i-1],col[(i+1)%Q])),
                      dest.index((row[i],col[(i+1)%Q]))])
    assert sorted(o for r in index for o in r[4:])==list(range(3*Q))
    edges=[]
    for h,r in enumerate(index):
        dests=[r[4],r[6],index[h-1][6],r[5]]
        edges.extend((r[u],r[2+v],dests[2*u+v]) for u in range(2) for v in range(2))
    assert sorted(edges)==sorted(sum(groups,[]))
    return index


CODE=r'''
extern "C" __global__ void prep(const float* __restrict__ a,const float* __restrict__ b,
    float * __restrict__ x,float * __restrict__ y,const int *idx,int base) {
    int h=blockIdx.y+base;
    idx+=7*h;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int j=i/K*W+i%K;
    const float *au=a+idx[0]*D+j,*aw=a+idx[1]*D+j;
    const float *bu=b+idx[2]*D+i,*bv=b+idx[3]*D+i;
    float u=au[0],v=au[K],w=aw[0],z=aw[K];
    x+=h*5*S+i; y+=h*5*S+i;
    x[0]=u+z;x[S]=w+z;x[2*S]=u+v;x[3*S]=w-u;x[4*S]=v-z;
    u=bu[0];v=bv[0];w=bu[S];z=bv[S];
    y[0]=u+z;y[S]=v-z;y[2*S]=w-u;y[3*S]=u+v;y[4*S]=w+z;
}
extern "C" __global__ void post(const float * __restrict__ z,float * __restrict__ c,
    const int *idx,int base) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int h=blockIdx.y+base;
    idx+=7*h;
    const float *p=z+h*7*D+i,*q=z+((h+1)%16)*7*D+i;
    float a=p[0],b=p[D],d=p[2*D],e=p[3*D],f=p[4*D],g=p[5*D],t=p[6*D];
    c[idx[4]*D+i]=a+e-f+t;
    c[idx[5]*D+i]=a-b+d+g;
    c[idx[6]*D+i]=(d+f)+(q[D]+q[3*D]);
}
'''


def source(k):
    return f"#define K {k}\n#define W {2*k}\n#define S {2*k*k}\n#define D {4*k*k}\n"+CODE


def build(cp,a,b,c,seed,chunk):
    import numpy as np
    from cupy.cuda import cublas
    w=a.shape[1]
    k=w//2
    s=w*k
    d=w*w
    matrix=indices(seed)
    table=cp.asarray(matrix,dtype='i')
    x,y=[cp.empty((Q,5,s),dtype='f') for _ in range(2)]
    z=cp.empty((Q,7,d),dtype='f')
    module=cp.RawModule(code=source(k))
    prep,post=[module.get_function(name) for name in ("prep","post")]
    one,zero=np.array(1,'f'),np.array(0,'f')
    handle=cp.cuda.device.get_cublas_handle()
    def operands(h,g):
        i,j,l,r=matrix[h][:4]
        left=[x.data.ptr+4*(5*h+o)*s for o in range(5)]
        right=[y.data.ptr+4*(5*h+o)*s for o in range(5)]
        left[2:2]=[a.data.ptr+4*i*d,a.data.ptr+4*(j*d+k)]
        right.insert(1,b.data.ptr+4*l*d)
        right.insert(4,b.data.ptr+4*(r*d+s))
        return left[g],right[g],z.data.ptr+4*(7*h+g)*d
    batches=[]
    for start in range(0,Q,chunk):
        jobs=[]
        for gates,lda in [((0,1,4,5,6),k),((2,3),w)]:
            rows=[operands(h,g) for h in range(start,start+chunk) for g in gates]
            xx,yy,zz=[cp.asarray(col,dtype=cp.uint64) for col in zip(*rows)]
            jobs.append((xx,yy,zz,lda,len(rows)))
        batches.append((np.int32(start),jobs))
    def multiply(jobs):
        for xx,yy,zz,lda,count in jobs:
            cublas.sgemmBatched(handle,0,0,w,w,k,one.ctypes.data,yy.data.ptr,w,
                                xx.data.ptr,lda,zero.ctypes.data,zz.data.ptr,w,count)
    def begin(i):
        prep((s//256,chunk),(256,),(a,b,x,y,table,batches[i][0]))
    def finish(i):
        post((d//256,chunk),(256,),(z,c,table,batches[i][0]))
    if chunk==Q:
        def run():
            begin(0)
            multiply(batches[0][1])
            finish(0)
    else:
        pre,out=[cp.cuda.Stream(non_blocking=True) for _ in range(2)]
        main=cp.cuda.Stream.null
        start,done=[cp.cuda.Event(disable_timing=True) for _ in range(2)]
        packed,product=[[cp.cuda.Event(disable_timing=True) for _ in batches] for _ in range(2)]
        def run():
            start.record()
            pre.wait_event(start)
            for i,(_,jobs) in enumerate(batches):
                with pre:
                    begin(i)
                    packed[i].record()
                main.wait_event(packed[i])
                multiply(jobs)
                product[i].record()
                if i:
                    with out:
                        out.wait_event(product[i])
                        finish(i-1)
            with out:
                finish(len(batches)-1)
                done.record()
            main.wait_event(done)
    return run, x.nbytes+y.nbytes+z.nbytes
