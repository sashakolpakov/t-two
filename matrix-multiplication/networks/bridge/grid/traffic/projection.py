"""Fuse W16 point products, path sums and both first Z projections on a cycle."""
import inspect

TILE=(3,2,2,2)
STRIDE=19

KERNEL = r"""
#define SIDE 18
#define SPAN (SIDE*STRIDE*AREA)
#define PITCH 3420706
__device__ __forceinline__ int place(int h) {
    return ((h/SIDE)*STRIDE+h%SIDE)*AREA;
}

__device__ __forceinline__ float joined(const float* bank, int block, int pitch,
                                       int2 pair, int lane) {
    const float* p=bank + (wide)block*pitch*AREA + lane;
    float v = p[(pair.x-1)*AREA];
    if(pair.y) v+=p[(pair.y-1)*AREA];
    return v;
}

// Each half warp owns one projected 4x4 tile. Traverse only live terms,
// in CSR order. A projected address is present iff the row is nonempty.
template<int N>
__device__ __forceinline__ void project(const float *s, float *z, const int *out,
        int dst, int sign, const int *terms, int j) {
    if (!dst) return;
    float sum[N];
    for (int l=1; l<=terms[0]; ++l) {
        int key = terms[l];
        int index = abs(key)-1+j;
        #pragma unroll
        for (int b=0; b<N; ++b) {
            float v=s[b*SPAN+index];
            if ((key<0)!=(sign<0)) v=-v;
            if (l==1) sum[b]=v;
            else sum[b]+=v;
        }
    }
    #pragma unroll
    for (int b=0; b<N; ++b)
        z[((wide)out[b]*PITCH+dst-1)*AREA+j]=sum[b];
}

extern "C" __global__ void cycle(const float* __restrict__ x, const float* __restrict__ y,
    float* __restrict__ z, const int* __restrict__ tour, const int* __restrict__ heads,
    const int4* __restrict__ pairs, const int* __restrict__ targets,
    const int* __restrict__ cols) {
    extern __shared__ float s[];
    const int head=blockIdx.x;
    const int sign=heads[head], key=abs(sign)-1;
    int g=threadIdx.x/AREA, j=threadIdx.x%AREA;
    const int *terms=cols+(key*36+g)*19;
    int dst=targets[head*36+g];
    float first[9],carry[9];

    #pragma unroll 1
    for(int k=0;k<16;++k) {
        const int* row=tour+7*k;
        #pragma unroll
        for(int ii=0;ii<9;++ii) {
            // Keep only the diagonal values across k. Reload the aligned
            // 16-byte address tuple from cache instead of retaining 36
            // more registers per thread across both barriers.
            int4 v;
            asm volatile("ld.global.v4.s32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(pairs+head*324+g+ii*36));
            bool live=(v.x | v.y)!=0;
            unsigned mask=__ballot_sync(0xffffffffu,live);
            if(live) {
                int2 ix=make_int2(v.x,v.y), iy=make_int2(v.z,v.w);
                float a = joined(x,row[0],PITCH,ix,j), b = joined(x,row[1],PITCH,ix,j);
                float c = joined(y,row[2],PITCH,iy,j), d = joined(y,row[3],PITCH,iy,j);
                float ac,ad,bc,bd;
                #pragma unroll
                for (int r=0; r<U; ++r) {
                    int i = j/U*U+r, h = r*U+j%U;
                    float l0 = __shfl_sync(mask,a,i,AREA), l1 = __shfl_sync(mask,b,i,AREA);
                    float r0 = __shfl_sync(mask,c,h,AREA), r1 = __shfl_sync(mask,d,h,AREA);
                    if (!r) {
                        ac = l0*r0; ad = l0*r1; bc = l1*r0; bd = l1*r1;
                    } else {
                        ac += l0*r0; ad += l0*r1; bc += l1*r0; bd += l1*r1;
                    }
                }
                int offset=place(g+ii*36)+j;
                s[SPAN+offset]=ad;
                s[2*SPAN+offset]=bc;
                if (k) s[offset]=__fadd_rn(carry[ii],ac);
                else first[ii]=ac;
                carry[ii]=bd;
            }
        }
        __syncthreads();
        if(k) project<3>(s,z,row+4,dst,sign,terms,j);
        else project<2>(s+SPAN,z,row+5,dst,sign,terms,j);
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<9;++i)
        if(pairs[head*324+g+i*36].x)
            s[place(g+i*36)+j]=__fadd_rn(carry[i],first[i]);
    __syncthreads();
    project<1>(s,z,tour+4,dst,sign,terms,j);
}
"""


def tables(np):
    import dense, stream
    w=np.asarray(stream.heavy.medium(16,3),dtype='i')
    meta,live,cols=dense.syntax(np,stream,16,w)
    # Group neighboring prefixes without changing any signed fiber.
    stride=STRIDE
    perm=np.arange(18**4).reshape(*(k for j in TILE for k in (18//j,j)))
    perm=perm.transpose(0,2,4,6,1,3,5,7).ravel()
    perm=perm[live.any(1)[np.abs(meta[perm,0])-1]]
    m=meta[perm]
    assert len(m)==101885
    # A positive or negative one-based offset into a padded shared plane.
    edges=cols[:,:,:,1:]
    h=np.abs(edges)-1
    edges[:]=np.sign(edges)*((h//18*stride+h%18)*16+1)
    pairs=np.empty((len(perm),324,4),'i')
    for s in range(3):
        look,n=stream.projections(16,s)
        assert n==3420706
        if s<2:
            for i,bank in enumerate(look):
                pairs[:,:,2*s+i]=bank.reshape(-1,324)[m[:,1+2*s+i]]
        else:
            stars=np.stack(look,axis=1).ravel()
            stars[stars!=0]=np.arange(1,n+1,dtype='i')
            targets=stars.reshape(-1,18,2)[perm].transpose(0,2,1).copy()
    pairs[live[np.abs(m[:,0])-1]==0]=0
    # Move a singleton to the first slot. Pairs retain their original order.
    for j in (0,2):
        one=pairs[:,:,j]==0
        pairs[:,:,j][one]=pairs[:,:,j+1][one]
        pairs[:,:,j+1][one]=0
    return m[:,0].copy(),pairs,targets,cols


def bind(cp,np,plan,previous):
    """Share the baseline's buffers and reuse all eight outer map calls."""
    import stream, wires
    stride=STRIDE
    cap=88
    calls=inspect.getclosurevars(previous).nonlocals['calls']
    names=[k.name for k,*_ in calls]
    lo=names.index('fused')
    hi=lo+642
    assert names[lo:hi]==['fused','apply']*321
    x,y,_,_,_,tour,_,nx,ny=calls[lo][3]
    z=calls[lo+1][3][1]
    assert len(tour)==16 and nx==ny==3420706 and z.size==48*3420706*16
    tables_gpu=tuple(cp.asarray(t,blocking=True) for t in tables(np))
    source=f"#define U 4\n#define STRIDE {stride}\n"+stream.CUDA+KERNEL
    kernel=cp.RawKernel(source,'cycle',options=(f'--maxrregcount={cap}',))
    size=3*18*stride*16*4
    kernel.max_dynamic_shared_size_bytes=size
    grid=(len(tables_gpu[0]),)
    args=(x,y,z,tour,*tables_gpu)
    def middle():
        kernel(grid,(576,),args,shared_mem=size)
    before,after=calls[:lo],calls[hi:]
    before,info=wires.inputs(cp,np,plan,before)
    before[-1][0].compile()

    def run():
        for fn,dims,block,params in before:
            fn(dims,block,params)
        middle()
        for fn,dims,block,params in after:
            fn(dims,block,params)
    extra=sum(t.nbytes for t in tables_gpu)+info['extra_allocated_bytes']
    return run,dict(registers=kernel.num_regs,local=kernel.local_size_bytes,
                    shared=size,blocks=grid[0],threads=576,tile=list(TILE),
                    extra_table_bytes=int(extra),wires=info,launches=len(before)+1+len(after))
