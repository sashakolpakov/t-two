"""Fuse W32 point products and the two first Z projections on each suffix square.

One block owns one four-digit prefix. Warp w visits columns w and w+17 in
ascending row order. Keep the column sums in registers, sign each completed
point once, and read horizontal sums from strips in shared memory. No
partial sum crosses a thread or a grouping boundary. The remaining output
maps are untouched. Run python3 -B fusion.py for the CPU checks.
"""

SOURCE = r"""
#define D 34
#define DD (D*D)
#define PAIRS (U*U/2)
#if U==10
#define MASK 0x01ffffffu
#define WIDTH 25
#define PARTS 2
#elif U==8
#define MASK 0xffffffffu
#define WIDTH 32
#define PARTS 1
#else
#error Unsupported leaf
#endif
typedef unsigned long long wide;

__device__ __forceinline__ float2 add_pair(float2 a,float2 b) {
    return make_float2(__fadd_rn(a.x,b.x),__fadd_rn(a.y,b.y));
}
__device__ __forceinline__ float2 load_pair(const float2* bank,int p,int q,int j) {
    float2 val=bank[(wide)((p?p:q)-1)*PAIRS+j];
    if(p && q) val=add_pair(val,bank[(wide)(q-1)*PAIRS+j]);
    return val;
}

// The bottom half of a 10x10 tile starts five rows after the top.
// A lane owns one adjacent pair of columns in each of those rows.
__device__ __forceinline__ void product(const float2* x,const float2* y,
    int p,int q,int r,int s,int lane,float2 (&out)[PARTS]) {
    float2 left[PARTS],right[PARTS];
    #pragma unroll
    for(int t=0;t<PARTS;t++) {
        left[t]=load_pair(x,p,q,t*WIDTH+lane);
        right[t]=load_pair(y,r,s,t*WIDTH+lane);
    }
    int row=lane/(U/2), col=lane%(U/2);
    #pragma unroll
    for(int k=0;k<U;k++) {
        const int src=(k%(U/PARTS))*(U/2)+col;
        float b0=__shfl_sync(MASK,right[k/(U/PARTS)].x,src);
        float b1=__shfl_sync(MASK,right[k/(U/PARTS)].y,src);
        #pragma unroll
        for(int t=0;t<PARTS;t++) {
            float a=__shfl_sync(MASK,(k&1)?left[t].y:left[t].x,row*(U/2)+k/2);
            // Make the original first multiply and subsequent FMA rounding explicit.
            if(!k) out[t]=make_float2(__fmul_rn(a,b0),__fmul_rn(a,b1));
            else {
                out[t].x=__fmaf_rn(a,b0,out[t].x);
                out[t].y=__fmaf_rn(a,b1,out[t].y);
            }
        }
    }
}

__device__ __forceinline__ bool negative(int v) {
    return v<2 || v>=21;
}

extern "C" __global__ void __launch_bounds__(544) fused(
    const float2* __restrict__ x,const float2* __restrict__ y,float2* __restrict__ bank,
    const int* __restrict__ meta,const int* __restrict__ live,
    const int* __restrict__ x0,const int* __restrict__ x1,
    const int* __restrict__ y0,const int* __restrict__ y1,
    const int* __restrict__ z0,const int* __restrict__ z1,
    int first,int n,int xb,int yb,int yc,int xs,int ys,int zb,int zc,int zs) {
    extern __shared__ float2 strip[];
    if(blockIdx.x>=n) return;
    const int base=first+blockIdx.x;
    const int* m=meta+base*5;
    const int* cols=z0+base*D;
    const int* rows=z1+base*D;
    if(!cols[3]) return;  // uniform on the block
    const bool has0=cols[0]!=0,has1=cols[1]!=0;
    const bool prefix_neg=m[0]<0;
    live+=(abs(m[0])-1)*DD;
    x0+=m[1]*DD; x1+=m[2]*DD; y0+=m[3]*DD; y1+=m[4]*DD;
    int tid=threadIdx.x, warp=tid/32, lane=tid%32;
    float2 vertical[2][PARTS];
    #pragma unroll 1
    for(int start=0;start<D;start+=STRIP) {
        if(lane<WIDTH) {
            #pragma unroll 1
            for(int i=0;i<STRIP && start+i<D;i++) {
                int a=start+i;
                #pragma unroll
                for(int side=0;side<2;side++) {
                    int b=warp+17*side;
                    int h=a*D+b;
                    if(!live[h]) continue;
                    int p=x0[h],q=x1[h],r=y0[h],s=y1[h];
                    if(q) q+=xs-xb;
                    if(r) r-=yb;
                    if(s) s+=ys-yc;
                    float2 val[PARTS];
                    product(x,y,p,q,r,s,lane,val);
                    const bool neg=prefix_neg ^ negative(a) ^ negative(b);
                    // Initialize from the first contributing term, even if
                    // the term is negative zero. Column 2 has no output.
                    int head=(has0 && b!=0)?0:((has1 && b!=1)?1:2);
                    #pragma unroll
                    for(int t=0;t<PARTS;t++) {
                        float2 v=neg?make_float2(-val[t].x,-val[t].y):val[t];
                        strip[(i*D+b)*PAIRS+t*WIDTH+lane]=v;
                        if(b!=2) vertical[side][t]=(a==head)?v:add_pair(vertical[side][t],v);
                    }
                }
            }
        }
        __syncthreads();
        // One thread per (row, adjacent entry pair). The first two columns
        // may be absent; column 2 is always live for an actual Z1 row.
        int i=tid/PAIRS, j=tid%PAIRS, a=start+i;
        if(i<STRIP && a<D && rows[a]) {
            const float2* ptr=strip+i*D*PAIRS+j;
            bool take0=has0 && a!=0, take1=has1 && a!=1;
            float2 total;
            if(take0) {
                total=ptr[0];
                if(take1) total=add_pair(total,ptr[PAIRS]);
                total=add_pair(total,ptr[2*PAIRS]);
            } else if(take1) total=add_pair(ptr[PAIRS],ptr[2*PAIRS]);
            else total=ptr[2*PAIRS];
            #pragma unroll 8
            for(int b=3;b<D;b++) total=add_pair(total,ptr[b*PAIRS]);
            bank[(wide)(rows[a]+zs-zc-1)*PAIRS+j]=total;
        }
        __syncthreads();
    }
    if(lane<WIDTH) {
        #pragma unroll
        for(int side=0;side<2;side++) {
            int dst=cols[warp+17*side];
            if(dst) {
                #pragma unroll
                for(int t=0;t<PARTS;t++)
                    bank[(wide)(dst-zb-1)*PAIRS+t*WIDTH+lane]=vertical[side][t];
            }
        }
    }
}
"""


class _Launch:
    name = "fused"

    def __init__(self, cp, u, strip):
        assert u in (8,10) and strip in (4,6)
        self.shared = strip*34*u*u*4
        self.kernel = cp.RawKernel(f"#define U {u}\n#define STRIP {strip}\n"+SOURCE, self.name)
        self.kernel.compile()
        self.kernel.max_dynamic_shared_size_bytes = self.shared

    def __getattr__(self, key):
        return getattr(self.kernel,key)

    def __call__(self, grid, block, args):
        self.kernel(grid,block,args,shared_mem=self.shared)


def replace(cp, seq, u, strip):
    """Return a new launch list using the exact original map and bank pointers."""
    kernel = _Launch(cp,u,strip)
    out = []
    i = 0
    while i < len(seq):
        if seq[i][0].name != "points":
            assert seq[i][0].name != "recover"
            out.append(seq[i])
            i += 1
            continue
        assert seq[i+1][0].name == "recover"
        x,y,piece,meta,live,x0,x1,y0,y1,first,n,xb,yb,yc,xs,ys = seq[i][3]
        prev,bank,m,cols,z0,z1,begin,length,zb,zc,zs = seq[i+1][3]
        assert piece is prev and m is meta and begin==first and n==length==34**2
        assert piece.size == 34**4*u*u
        args = x,y,bank,meta,live,x0,x1,y0,y1,z0,z1,first,n,xb,yb,yc,xs,ys,zb,zc,zs
        out.append((kernel,(int(n),),(544,),args))
        i += 2
    assert len(out)<len(seq)
    return out


def check():
    """Verify ownership, both signed sums and order against the original CSR."""
    from pathlib import Path
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import numpy as np
    import dense
    import stream
    from types import SimpleNamespace

    w = np.asarray(stream.heavy.medium(32,5),dtype="i")
    meta,live,cols = dense.syntax(np,stream,32,w)
    assert np.array_equal(np.sign(w),[(-1 if v<2 or v>=21 else 1) for v in range(34)])
    assert set(np.sign(meta[:,0]))=={-1,1}
    for u in (8,10):
        parts = 1 if u==8 else 2
        width = u*u//(2*parts)
        for lane in range(width):
            r,c = divmod(lane,u//2)
            for t in range(parts):
                pos = t*width+lane
                row = r+t*(u//parts)
                for k in range(u):
                    x = t*width+r*(u//2)+k//2
                    y = k//(u//parts)*width+k%(u//parts)*(u//2)+c
                    assert 2*x+k%2 == row*u+k and 2*y == k*u+2*c
                assert 2*pos == row*u+2*c
        for strip in (4,6):
            assert strip*u*u//2 <= 544
            stub = SimpleNamespace(compile=lambda:None)
            cp = SimpleNamespace(RawKernel=lambda *args:stub)
            piece = SimpleNamespace(size=34**4*u*u)
            data = list(range(21))
            point = (*data[:2],piece,*data[3:9],data[11],1156,*data[13:18])
            recover = (piece,data[2],data[3],None,data[9],data[10],data[11],1156,*data[18:])
            other = (SimpleNamespace(name="apply"),(),(),())
            seq = [other,(SimpleNamespace(name="points"),(),(),point),
                   (SimpleNamespace(name="recover"),(),(),recover),other]
            before,(fn,grid,block,args),after = replace(cp,seq,u,strip)
            assert before is after is other and fn.name=="fused"
            data[12] = 1156
            assert list(args)==data and grid==(1156,) and block==(544,)
            assert fn.shared==stub.max_dynamic_shared_size_bytes==strip*34*u*u*4
    for strip in (4,6):
        for mask,adj in zip(live,cols,strict=True):
            column,row = adj[:,:,0]
            if not column[3]:
                assert not mask.any() and not adj.any()
                continue
            vertical = [[] for _ in range(34)]
            for start in range(0,34,strip):
                shared = {}
                for a in range(start,min(start+strip,34)):
                    for warp in range(17):
                        for b in (warp,warp+17):
                            h = a*34+b
                            if not mask[h]:
                                continue
                            v = int(np.sign(w[a])*np.sign(w[b]))*(h+1)
                            shared[a,b] = v
                            if b!=2:
                                head = 0 if column[0] and b!=0 else 1 if column[1] and b!=1 else 2
                                assert (a==head) == (not vertical[b])
                                vertical[b].append(v)
                for a in range(start,min(start+strip,34)):
                    if row[a]:
                        take = [b for b in (0,1) if column[b] and a!=b]+list(range(2,34))
                        got = [shared[a,b] for b in take]
                        assert got==adj[1,a,1:1+row[a]].tolist()
            for b,got in enumerate(vertical):
                assert got==adj[0,b,1:1+column[b]].tolist()
    print("Both widths, both strip heights and all 256 signed suffix tables verified.")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    check()
