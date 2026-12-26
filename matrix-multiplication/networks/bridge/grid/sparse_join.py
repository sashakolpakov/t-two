"""Fuse the W16 joins and 4-by-4 products without duplicating any input map.

Two independent points occupy a warp. Each 16-lane tile walks the inner
cycle, retaining the unfinished diagonal and the wraparound term. Only Z
crosses the kernel boundary. The signed adjoint is still stream.CUDA.apply.
"""


def tour(groups):
    """Orient each 2-by-2 path rectangle along the cycle of double outputs.

    Columns of the returned table are A0,A1,B0,B1,Z00,Z01,Z10. Z11 is the
    next Z00. The two singleton products and a completed double are written
    once per rectangle, except the first double which closes at the end.
    """
    if len(groups) == 1:
        assert groups == [[(0, 0, 0)]]
        return [(0,)*7]
    assert list(map(len, groups)) == [48, 16]
    paths = [entry for group in groups for entry in group]
    dest = {(a,b): o for a,b,o in paths}
    assert len(dest) == 64
    doubles = {}
    for a,b,o in paths:
        doubles.setdefault(o, []).append((a,b))
    assert sorted(doubles) == list(range(48))
    first = groups[1][0][2]
    start = doubles[first][0]
    a,b = start
    table = []
    for _ in range(16):
        x, = (i for i,j in dest if j == b and i != a)
        y, = (j for i,j in dest if i == a and j != b)
        table.append((a,x,b,y,dest[a,b],dest[a,y],dest[x,b]))
        (a,b), = (pair for pair in doubles[dest[x,y]] if pair != (x,y))
    assert (a,b) == start
    # Check both the one-owner property and the complete path multiset.
    for i, n in ((0,32), (2,32), (4,48)):
        assert sorted(v for row in table for v in row[i:i+n//16]) == list(range(n))
    emitted = []
    for k,(a,x,b,y,o,s,t) in enumerate(table):
        emitted.extend(((a,b,o), (a,y,s), (x,b,t), (x,y,table[(k+1)%16][4])))
    assert sorted(emitted) == sorted(paths)
    return table


KERNEL = r"""
__device__ __forceinline__ float joined(const float* bank, int block, int pitch,
                                       int2 pair, int lane) {
    const float* p = bank + (wide)block*pitch*AREA + lane;
    float v = p[((pair.x ? pair.x : pair.y)-1)*AREA];
    if (pair.x && pair.y) v += p[(pair.y-1)*AREA];
    return v;
}

extern "C" __global__ void fused(const float* __restrict__ x, const float* __restrict__ y,
    float* __restrict__ z, const int2* __restrict__ sx, const int2* __restrict__ sy,
    const int* __restrict__ tour, int count, int nx, int ny) {
    int tid = blockIdx.x*blockDim.x+threadIdx.x;
    int point = tid/AREA, j = tid%AREA;
    // An odd-length slab may have just its low half present in the last warp.
    unsigned mask = __ballot_sync(0xffffffffu,point < count);
    if (point >= count) return;
    int2 ix = sx[point], iy = sy[point];
    const int pitch = count*AREA;
    float* dst = z+tid;
#if GROUPS == 1
    float a = joined(x,0,nx,ix,j), b = joined(y,0,ny,iy,j);
    float total;
    #pragma unroll
    for (int r=0; r<U; ++r) {
        float l = __shfl_sync(mask,a,j/U*U+r,AREA);
        float h = __shfl_sync(mask,b,r*U+j%U,AREA);
        if (!r) total = l*h;
        else total += l*h;
    }
    *dst = total;
#else
    float first = 0, carry = 0;
    #pragma unroll 1
    for (int k=0; k<GROUPS; ++k) {
        const int* row = tour+7*k;
        float a = joined(x,row[0],nx,ix,j), b = joined(x,row[1],nx,ix,j);
        float c = joined(y,row[2],ny,iy,j), d = joined(y,row[3],ny,iy,j);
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
        dst[row[5]*pitch] = ad;
        dst[row[6]*pitch] = bc;
        if (k) dst[row[4]*pitch] = __fadd_rn(carry,ac);
        else first = ac;
        carry = bd;
    }
    dst[tour[4]*pitch] = __fadd_rn(carry,first);
#endif
}
"""


def build(cp, np, a, b, c, groups, plan):
    """Bind stream.plan's map calls, replacing only join, join, dots."""
    import stream
    table = tour(groups)
    blocks = (len(a), len(b), len(c))
    assert blocks == ((1,1,1) if len(table)==1 else (32,32,48))
    q, area = plan['Q'], 16
    assert plan['t']==16 and q==512
    assert all(v.shape[1:]==(4*q,4*q) for v in (a,b,c))
    layers = plan['layers']
    sizes = (layers[0][-1].rows, layers[1][-1].rows, layers[2][0].n)
    lengths = [area*n*count for n,count in zip(sizes,blocks)]
    peak = max(count*max([q*q]+[k.rows for k in stack[:-1]])*area
               for count,stack in zip(blocks,layers))
    z_size = max(len(p[0]) for p in plan['slabs'])*len(c)*area
    assert z_size < 2**31 and max(sizes)*area < 2**31
    scratch = max(peak*2,z_size)
    total = 4*(sum(lengths)+scratch)
    if total > cp.cuda.runtime.memGetInfo()[0]:
        raise MemoryError(f"Need {total/2**30:.2f} GiB plus addresses")
    module = cp.RawModule(code=f"#define U 4\n#define GROUPS {len(table)}\n"+stream.CUDA+KERNEL)
    module.compile()
    kernels = {key:module.get_function(key) for key in ('layout','apply','fused')}
    stars = [cp.empty(n,'f') for n in lengths]
    stage = cp.empty(scratch,'f')
    pool = (stage[:peak],stage[peak:2*peak])
    calls = []
    I = np.int32

    def upload(arr):
        nonlocal total
        if arr is None:
            return np.uint64(0)
        data = cp.asarray(arr, dtype='f' if arr.dtype.kind=='f' else 'i',
                          order='C', blocking=True)
        total += data.nbytes
        return data

    def emit(name, count, length, *args):
        calls.append((kernels[name], ((int(length)*area+255)//256,count), (256,), args))

    def apply(step, count, x, y, offset=0, pitch=None):
        emit('apply',count,step.rows,x,y,upload(step.ptr),upload(step.col),upload(step.scale),
             I(step.rows),I(step.n),I(pitch or step.rows),I(offset))

    for s,buf in enumerate((a,b)):
        count = blocks[s]
        emit('layout',count,q*q,buf,pool[0],upload(plan['coords'][s]),I(q),I(0))
        src = pool[0]
        for j,step in enumerate(layers[s]):
            dst = stars[s] if j==len(layers[s])-1 else pool[(j+1)%2]
            apply(step,count,src,dst)
            src = dst
    labels = upload(np.asarray(table,dtype=I))
    for p0,p1,offset,adj in plan['slabs']:
        gates = len(p0)
        assert p0.shape == p1.shape == (adj.n,2)
        emit('fused',1,gates,stars[0],stars[1],stage,upload(p0),upload(p1),labels,
             I(gates),I(sizes[0]),I(sizes[1]))
        apply(adj,len(c),stage,stars[2],offset,sizes[2])
    src = stars[2]
    for j,step in enumerate(layers[2]):
        dst = pool[j%2]
        apply(step,len(c),src,dst)
        src = dst
    emit('layout',len(c),q*q,src,c,upload(plan['coords'][2]),I(q),I(1))

    def run():
        for kernel, grid, block, params in calls:
            kernel(grid,block,params)
    return run, int(total)
