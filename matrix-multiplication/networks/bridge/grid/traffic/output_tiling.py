"""Schedule W16 output rows sharing a pair of prefix digits close together.

The first map keeps projected stars and results in their original locations.
An optional terminal fusion keeps only shared pivots in the second workspace.
Each row uses its original signed CSR terms in exactly the original order.

Run python3 -B output_tiling.py to check the tables on the CPU.
"""
from hashlib import sha256


CUDA = r"""
__device__ __forceinline__ float4 fetch_z(const float4* x, int key, int lane) {
    float4 v=x[(abs(key)-1)*4+lane];
    if (key<0) return make_float4(-v.x,-v.y,-v.z,-v.w);
    return v;
}
__device__ __forceinline__ void plus_z(float4 &a, float4 b) {
    a.x+=b.x; a.y+=b.y; a.z+=b.z; a.w+=b.w;
}

template<int N>
__device__ __forceinline__ float4 row_z(const float4* x,const int4* table,int lane) {
    int4 first=table[0];
    float4 a=fetch_z(x,first.x,lane), b=fetch_z(x,first.y,lane);
    plus_z(a,b);
    if (N>=4) {
        float4 c=fetch_z(x,first.z,lane), d=fetch_z(x,first.w,lane);
        plus_z(a,c); plus_z(a,d);
    }
    #pragma unroll 2
    for(int i=1;i<N/4;++i) {
        int4 keys=table[i];
        float4 e=fetch_z(x,keys.x,lane), f=fetch_z(x,keys.y,lane);
        float4 g=fetch_z(x,keys.z,lane), h=fetch_z(x,keys.w,lane);
        plus_z(a,e); plus_z(a,f); plus_z(a,g); plus_z(a,h);
    }
    if (N>4 && N%4) {
        int4 tail=table[N/4];
        plus_z(a,fetch_z(x,tail.x,lane));
        if (N%4>1) plus_z(a,fetch_z(x,tail.y,lane));
        if (N%4>2) plus_z(a,fetch_z(x,tail.z,lane));
    }
    return a;
}

extern "C" __global__ void tiled_z(const float4* __restrict__ x,
    float4* __restrict__ y,const int2* __restrict__ rows,
    const int4* __restrict__ terms,int n,int pitch) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=4*n) return;
    int lane=i%4;
    int2 row=rows[i/4];
    const int4* table=terms+(row.y>>5);
    const float4* src=x+blockIdx.y*pitch*4;
    float4 s;
    #define Z_CASE(k) case k: s=row_z<k>(src,table,lane); break;
    switch(row.y&31) {
        Z_CASE(2) Z_CASE(4) Z_CASE(6) Z_CASE(15)
        Z_CASE(17) Z_CASE(18) Z_CASE(28) Z_CASE(30)
        default: return;
    }
    y[(blockIdx.y*n+row.x)*4+lane]=s;
}
"""

TRANSPOSED = r"""
#if LANES == 16
typedef float vec;
__device__ __forceinline__ vec flip_z(vec v,unsigned sign) {
    return __uint_as_float(__float_as_uint(v)^sign);
}
__device__ __forceinline__ void inc_z(vec &a,vec b) { a+=b; }
#else
typedef float2 vec;
__device__ __forceinline__ vec flip_z(vec v,unsigned sign) {
    return make_float2(__uint_as_float(__float_as_uint(v.x)^sign),
                       __uint_as_float(__float_as_uint(v.y)^sign));
}
__device__ __forceinline__ void inc_z(vec &a,vec b) { a.x+=b.x; a.y+=b.y; }
#endif
template<int N>
__device__ __forceinline__ vec sum_z(const vec* src,const unsigned* col) {
    vec sum;
    #pragma unroll
    for(int k=0;k<N;k++) {
        unsigned key=col[k*WIDTH];
        vec v=flip_z(src[key&0x7fffffffu],key&0x80000000u);
        if(k==0) sum=v;
        else inc_z(sum,v);
    }
    return sum;
}
extern "C" __global__ void transpose_z(const vec* __restrict__ x,
    vec* __restrict__ y,const int2* __restrict__ rows,
    const unsigned* __restrict__ terms,int n,int pitch) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=LANES*n) return;
    int lane=i%LANES;
    int2 row=rows[i/LANES];
    const unsigned* col=terms+(row.y>>5);
    const vec* src=x+(unsigned long long)blockIdx.y*pitch*LANES+lane;
    vec s;
    #define Z_CASE(k) case k: s=sum_z<k>(src,col); break;
    switch(row.y&31) {
        Z_CASE(2) Z_CASE(4) Z_CASE(6) Z_CASE(15)
        Z_CASE(17) Z_CASE(18) Z_CASE(28) Z_CASE(30)
        default: return;
    }
    y[(blockIdx.y*n+row.x)*LANES+lane]=s;
}
"""


def pair_keys(np, step):
    """Find an unordered prefix-digit pair common to every term of each row.

    A Z star has four prefix digits a,b,c,d and one suffix digit e.
    Its four consumers can be grouped by the two keys {a,b} and {c,d}.
    Obtain the labels from the same interleaved numbering as stream.plan.
    Intersect the two possible keys over every incident star, checking the
    intersection directly. A tie affects only traversal, never the values.
    """
    import stream
    lookup,n = stream.projections(16,2)
    assert n == step.n == 3420706
    ids = np.flatnonzero(np.stack(lookup,axis=1).ravel()).astype("i")//2
    a,b,c,d,e = stream.digits(ids,5,18)
    left = np.minimum(a,b)*18+np.maximum(a,b)
    right = np.minimum(c,d)*18+np.maximum(c,d)
    address = np.abs(step.col)-1
    lengths = np.diff(step.ptr)
    start = step.ptr[:-1]
    first = address[start]
    keys = left[first]
    repeated = np.repeat(keys,lengths)
    valid = np.logical_and.reduceat((left[address]==repeated)|(right[address]==repeated),start)
    keys[~valid] = right[first[~valid]]
    repeated = np.repeat(keys,lengths)
    assert np.all((left[address]==repeated)|(right[address]==repeated))
    return keys,np.minimum.reduceat(e[address],start)


def prepare(np, step, order="pair", lanes=4, width=16):
    """Pack the row traversal. Scalar and float2 tables use width-row panels."""
    assert step.scale is None and step.rows==857206 and len(step.col)==11453836
    lengths = np.diff(step.ptr)
    assert set(np.unique(lengths)) == {2,4,6,15,17,18,28,30}
    if order in ("pair","local"):
        keys, suffix = pair_keys(np,step)
        sort = (suffix,lengths,keys)
        if order=="local":
            sort = (np.abs(step.col[step.ptr[:-1]]),*sort)
        perm = np.lexsort(sort).astype("i")
    elif order=="length":
        perm = np.argsort(lengths,kind="stable").astype("i")
    elif order=="original":
        perm = np.arange(step.rows,dtype="i")
    else:
        raise ValueError("order must be pair, local, length or original")
    lengths = lengths[perm]
    src = step.ptr[perm]
    if lanes in (8,16):
        assert width in (2,4,8,16,32)
        sizes = np.maximum.reduceat(lengths,np.arange(0,len(lengths),width))
        offsets = np.cumsum(sizes,dtype="i")-sizes
        first = np.repeat(offsets,width)[:step.rows]*width+np.arange(step.rows,dtype="i")%width
        assert sizes.sum()*width < 1<<26
        desc = np.column_stack((perm,first*32+lengths)).astype("i")
        data = np.zeros(int(sizes.sum())*width,dtype="u4")
        for k in range(int(lengths.max())):
            take = np.flatnonzero(lengths>k)
            col = step.col[src[take]+k]
            offset = (np.abs(col)-1)*lanes
            data[first[take]+k*width] = offset.astype("u4") | ((col<0).astype("u4")<<31)
        return desc,data
    assert lanes==4
    chunks = (lengths+3)//4
    offsets = np.cumsum(chunks,dtype="i")-chunks
    assert offsets[-1] < 1<<26
    desc = np.column_stack((perm,offsets*32+lengths)).astype("i")
    data = np.zeros(4*int(chunks.sum()),dtype="i")
    for k in range(int(lengths.max())):
        take = np.flatnonzero(lengths>k)
        data[offsets[take]*4+k] = step.col[src[take]+k]
    return desc,data.reshape(-1,4)


TAIL = r"""
__device__ __forceinline__ float4 neg4(float4 a) {
    return make_float4(-a.x,-a.y,-a.z,-a.w);
}
__device__ __forceinline__ float4 read4(const float4* src,int key,int lane) {
    float4 v=src[(abs(key)-1)*4+lane];
    return key<0?neg4(v):v;
}
__device__ __forceinline__ float4 add4(float4 a,float4 b) {
    return make_float4(a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w);
}
__device__ __forceinline__ float4 next4(float4 a,const float4* bank,int key,int code,int lane) {
    if(code&1) a=neg4(a);
    if(!key) return a;
    float4 b=read4(bank,key,lane);
    if(code&4) return b;
    return (code&2)?add4(b,a):add4(a,b);
}
extern "C" __global__ void finish_z(const float4 *x,float4 *pool,float4 *y,
    const int4 *terms,const int2 *flags,int n,int pitch,int width,int start) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=4*n) return;
    int row=i/4,lane=i%4;
    int4 t=terms[row];
    int2 h=flags[row];
    const float4 *src=x+blockIdx.y*pitch*4;
    float4 *bank=pool+blockIdx.y*width*4;
    float4 v=t.x?read4(src,t.x,lane):make_float4(0.f,0.f,0.f,0.f);
    if(t.y) v=add4(v,read4(src,t.y,lane));
    if(LEVEL>0) v=next4(v,bank,t.z,h.y,lane);
    if(LEVEL>1) v=next4(v,bank,t.w,h.y>>3,lane);
    if(LEVEL>2) v=next4(v,bank,h.x,h.y>>6,lane);
    if(LEVEL==3) y[((blockIdx.y*2048+(row/512)*4+lane)*512)+row%512]=v;
    else bank[(start+row)*4+lane]=v;
}
"""


def digit_tables(np,plan):
    """Inline single-consumer nodes and cache all 16-consumer nodes.

    After the scaled third output map the remaining four maps have at
    most two terms per row. Every binary row after the first of those
    has one private operand and one shared pivot. Work backwards from
    each pivot and each final tile, through only its private predecessors.
    """
    steps = plan["layers"][2][3:]
    assert len(steps)==4 and all(s.scale is None and np.diff(s.ptr).max()==2 for s in steps)
    labels,targets = [],[]
    width = 0
    for s in steps[1:]:
        uses = np.bincount(np.abs(s.col)-1,minlength=s.n)
        assert set(np.unique(uses))=={1,16}
        keep = np.flatnonzero(uses==16)
        label = np.zeros(s.n,dtype="i")
        label[keep] = width+1+np.arange(len(keep),dtype="i")
        labels.append(label)
        targets.append(keep)
        width += len(keep)
    loc = plan["coords"][2]
    assert np.array_equal(np.sort(loc),np.arange(512**2))
    targets.append(np.argsort(loc))
    tables = []
    visits = [0]*4
    start = 0
    for level,target in enumerate(targets):
        # The first two columns hold values before the four digit passes.
        # The next three are signed one-based pivot labels. Each pass uses
        # three flags: private negation, pivot first, pivot only.
        table = np.zeros((len(target),6),dtype="i")
        row = target
        for j in range(level,-1,-1):
            s = steps[j]
            valid = np.flatnonzero(row>=0)
            visits[j] += len(valid)
            dst = row[valid]
            begin = s.ptr[dst]
            two = s.ptr[dst+1]-begin==2
            a = s.col[begin]
            b = np.where(two,s.col[begin+two],0)
            if j==0:
                table[valid,0],table[valid,1] = a,b
                break
            bank = labels[j-1]
            u = np.sign(a)*bank[np.abs(a)-1]
            v = np.sign(b)*bank[np.abs(b)-1]
            assert np.all((u[two]!=0) ^ (v[two]!=0))
            private = np.where(u!=0,b,a)
            table[valid,1+j] = u+v
            code = (private<0).astype("i") + 2*(u!=0) + 4*(private==0)
            table[valid,5] |= code.astype("i") << (3*(j-1))
            row = np.full(len(target),-1,dtype="i")
            row[valid] = np.abs(private)-1
        tables.append((start,table[:,:4].copy(),table[:,4:].copy()))
        start += len(target)
    assert visits == [s.rows for s in steps]
    assert tables[-1][0] == width
    return tables,width


def terminal(cp,np,plan,after):
    """Replace the four unit-coefficient digit passes and the output layout."""
    assert [v[0].name for v in after[3:]]==["apply"]*4+["layout"]
    blocks = int(after[3][1][1])
    x,pool = after[3][3][:2]
    y = after[-1][3][1]
    tables,width = digit_tables(np,plan)
    steps = plan["layers"][2][3:]
    pitch = steps[0].n
    assert x.size>=blocks*pitch*16 and pool.size>=blocks*width*16
    assert y.size==blocks*2048**2
    calls = []
    digest = sha256()
    allocated = refs = 0
    for level,(start,terms,flags) in enumerate(tables):
        kernel = cp.RawKernel(f"#define LEVEL {level}\n"+TAIL,"finish_z")
        kernel.compile()
        digest.update(terms)
        digest.update(flags)
        allocated += terms.nbytes+flags.nbytes
        refs += int(np.count_nonzero(terms)+np.count_nonzero(flags[:,0])+len(terms))
        args = (x,pool,y,cp.asarray(terms,blocking=True),cp.asarray(flags,blocking=True),
                np.int32(len(terms)),np.int32(pitch),np.int32(width),np.int32(start))
        calls.append((kernel,((len(terms)*4+127)//128,blocks),(128,),args))
    replaced = sum(s.col.nbytes+s.ptr.nbytes for s in steps)+plan["coords"][2].nbytes
    previous = sum(len(s.col)+s.rows for s in steps)+2*512**2
    return calls,dict(pivots=width,table_sha256=digest.hexdigest(),
                      logical_bytes_eliminated=(previous-refs)*blocks*64,
                      extra_allocated_bytes=allocated,replaced_table_bytes=replaced)


def bind(cp,np,plan,after,order="pair",threads=128,registers=None,lanes=4,width=16,finish=False):
    """Replace the first output apply and reuse its buffers and all later calls."""
    assert plan["t"]==16 and plan["Q"]==512
    assert len(after)==8 and after[0][0].name=="apply"
    assert threads in (64,128,256)
    step = plan["layers"][2][0]
    x,y,_,_,_,n,pitch,nout,offset = after[0][3]
    blocks = int(after[0][1][1])
    assert (n,pitch,nout,offset)==(step.rows,step.n,step.rows,0)
    assert blocks in (1,48) and x.size>=blocks*step.n*16 and y.size>=blocks*step.rows*16
    assert max(n,pitch)*lanes < 2**31 and n*lanes*blocks < 2**31
    desc,terms = prepare(np,step,order,lanes,width)
    digest = sha256(desc)
    digest.update(terms)
    options = () if registers is None else (f"--maxrregcount={int(registers)}",)
    if lanes==4:
        kernel = cp.RawKernel(CUDA,"tiled_z",options=options)
    else:
        code = f"#define LANES {lanes}\n#define WIDTH {width}\n"+TRANSPOSED
        kernel = cp.RawKernel(code,"transpose_z",options=options)
    kernel.compile()
    args = (x,y,cp.asarray(desc,blocking=True),cp.asarray(terms,blocking=True),n,pitch)
    grid = ((lanes*step.rows+threads-1)//threads,blocks)
    first = (kernel,grid,(threads,),args)
    allocated = desc.nbytes+terms.nbytes
    replaced = step.ptr.nbytes+step.col.nbytes
    details = dict(order=order,threads=threads,lanes=lanes,width=width,registers=kernel.num_regs,
                   local=kernel.local_size_bytes,table_sha256=digest.hexdigest(),
                   extra_allocated_bytes=allocated,extra_numerical_bytes=0,
                   replaced_table_bytes=replaced,table_bytes_delta=allocated-replaced,
                   rows=step.rows,terms=len(step.col),calls=len(after))
    result = [first,*after[1:]]
    if finish:
        tail,info = terminal(cp,np,plan,after)
        result = [*result[:3],*tail]
        details["terminal"] = info
        details["calls"] = len(result)
        for field in ("extra_allocated_bytes","replaced_table_bytes"):
            details[field] += info[field]
        details["table_bytes_delta"] = details["extra_allocated_bytes"]-details["replaced_table_bytes"]
    return result,details


def check(np,step,order,lanes=4,width=16):
    desc,terms = prepare(np,step,order,lanes,width)
    dst = desc[:,0]
    assert np.array_equal(np.sort(dst),np.arange(step.rows))
    n = desc[:,1]&31
    assert np.array_equal(n,np.diff(step.ptr)[dst])
    begin = desc[:,1]>>5
    if lanes==4:
        assert np.array_equal(begin[1:]-begin[:-1],(n[:-1]+3)//4)
    # Follow the vector groups, including each partial tail. Check every
    # signed occurrence, which also checks every lane's serial sum order.
    for length in np.unique(n):
        ix = np.flatnonzero(n==length)
        if lanes>4:
            addr = begin[ix,None]+np.arange(length)*width
            keys = terms[addr]
            assert not np.any(keys%lanes)
            actual = ((keys&0x7fffffff)//lanes+1).astype("i")
            actual[keys>=0x80000000] *= -1
            expect = step.col[step.ptr[dst[ix],None]+np.arange(length)]
            assert np.array_equal(actual,expect)
            continue
        columns = [0,1]
        if length>=4:
            columns.extend((2,3))
        for group in range(1,length//4):
            columns.extend(range(group*4,group*4+4))
        if length>4:
            columns.extend(range(4*(length//4),length))
        assert columns==list(range(length))
        got = terms[(begin[ix,None]+np.arange((length+3)//4))].reshape(len(ix),-1)
        expect = step.col[step.ptr[dst[ix],None]+np.arange(length)]
        assert np.array_equal(got[:,columns],expect)
        assert not got[:,length:].any()
    print(order,lanes,"lanes verified",len(dst),"destinations and",len(step.col),"signed terms")


def check_terminal(np,plan):
    steps = plan["layers"][2][3:]
    source = np.random.default_rng(20261222).standard_normal((steps[0].n,4),dtype="f")
    source[::73] = np.float32(-0.0)
    source[::53] = np.float32(0.0)

    def read(x,key):
        a = x[np.abs(key)-1]
        a[key<0] *= -1
        return a

    reference = source
    for step in steps:
        values = read(reference,step.col)
        reference = values[step.ptr[:-1]]
        take = np.diff(step.ptr)==2
        reference[take] += values[step.ptr[:-1][take]+1]
    reference = reference[np.argsort(plan["coords"][2])]
    tables,width = digit_tables(np,plan)
    bank = np.full((width,4),np.nan,dtype="f")
    for level,(start,terms,flags) in enumerate(tables):
        a,b,c,d = terms.T
        v = read(source,a)
        v[a==0] = 0
        v[b!=0] += read(source,b[b!=0])
        for j in range(level):
            key = (c,d,flags[:,0])[j]
            assert np.max(np.abs(key))<=start
            code = (flags[:,1]>>(3*j))&7
            v[code&1!=0] *= -1
            extra = read(bank,key)
            v[code&4!=0] = extra[code&4!=0]
            both = (key!=0)&(code&4==0)
            left = both & (code&2!=0)
            v[left] = extra[left]+v[left]
            v[both&~left] += extra[both&~left]
        if level<3:
            bank[start:start+len(v)] = v
    assert reference.tobytes()==v.tobytes()
    print(width,"shared pivots and",len(v),"terminal tiles matched FP32 reference")


if __name__=="__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import stream
    import numpy as np
    if not __debug__:
        sys.exit("Enable assertions")
    plan = stream.plan(16)
    step = plan["layers"][2][0]
    for order in ("pair","length","original"):
        check(np,step,order)
    check(np,step,"pair",16)
    check(np,step,"local",8)
    check_terminal(np,plan)
