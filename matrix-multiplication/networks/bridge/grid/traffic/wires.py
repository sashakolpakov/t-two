"""Contract unit signed copies in the two W16 input stacks.

The unchanged layout places each block in a run of Q^2 tiles. Append
arithmetic intermediates in more runs of Q^2, interleaved by block, so
the original apply kernel always uses its original Q^2 source pitch.
The final stars are materialized in their original order and storage.
"""
from hashlib import sha256


GATHER = r"""
__device__ __forceinline__ float4 wire_read(const float4* x, int k, int j) {
    float4 v = x[(abs(k)-1)*4+j];
    if (k<0) return make_float4(-v.x,-v.y,-v.z,-v.w);
    return v;
}
__device__ __forceinline__ void wire_add(float4 &s, float4 v) {
    s.x+=v.x; s.y+=v.y; s.z+=v.z; s.w+=v.w;
}
extern "C" __global__ void gather_stars(const float4* __restrict__ x,
    float4* __restrict__ y, const int4* __restrict__ table, int rows, int pitch) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=4*rows) return;
    int4 t=table[i/4];
    int j=i%4;
    const float4 *input=x+blockIdx.y*pitch*4;
    float4 s=wire_read(input,t.x,j);
    if (t.y) wire_add(s,wire_read(input,t.y,j));
    if (t.z) wire_add(s,wire_read(input,t.z,j));
    if (t.w) wire_add(s,wire_read(input,t.w,j));
    y[blockIdx.y*rows*4+i]=s;
}
"""


def compact(np, layers, count):
    """Emit (stage, destination offset, pointer, signed index, magnitude).

    An offset of None identifies the final star array. Every other stage
    reads only completed earlier runs. A stage may straddle a run and get
    two launches, but no row crosses a launch boundary.
    """
    width = layers[0].n
    cursor = width
    aliases = np.arange(1,width+1,dtype=np.int32)
    for j, step in enumerate(layers):
        assert step.n == len(aliases)
        cols = np.sign(step.col)*aliases[np.abs(step.col)-1]
        if j == len(layers)-1:
            assert step.scale is None and np.diff(step.ptr).max() <= 4
            yield j, None, step.ptr, cols, None
            return
        length = np.diff(step.ptr)
        copy = length==1
        if step.scale is not None:
            copy &= step.scale[step.ptr[:-1]]==1
        rows = np.flatnonzero(~copy)
        nxt = np.empty(step.rows,dtype=np.int32)
        nxt[copy] = cols[step.ptr[:-1][copy]]
        if len(rows):
            entries = np.repeat(~copy,length)
            ptr = np.r_[0,length[rows].cumsum(dtype=np.int32)].astype(np.int32)
            packed = cols[entries]
            scales = None if step.scale is None else step.scale[entries]
            pos = 0
            while pos<len(rows):
                bank, within = divmod(cursor,width)
                offset = bank*width*count+within
                end = min(len(rows),pos+width-within)
                i, k = ptr[pos],ptr[end]
                nxt[rows[pos:end]] = np.arange(offset+1,offset+1+end-pos,dtype=np.int32)
                yield j, offset, ptr[pos:end+1]-i, packed[i:k], None if scales is None else scales[i:k]
                cursor += end-pos
                pos = end
        aliases = nxt


def four(np, ptr, cols):
    """Right-pad each terminal row. Zero is never a valid one-based index."""
    length = np.diff(ptr)
    assert length.min()>=1 and length.max()<=4
    data = np.zeros((len(length),4),dtype=np.int32)
    for i in range(4):
        take = length>i
        data[take,i] = cols[ptr[:-1][take]+i]
    return data


def inputs(cp, np, plan, before, vector=True):
    """Replace sparse_join's two input call lists. Use vector=False for CSR throughout."""
    assert plan["t"] == 16 and plan["Q"] == 512
    gather = cp.RawKernel(GATHER,"gather_stars") if vector else None
    width = plan["Q"]**2
    calls = []
    position = allocated = replaced = skipped = 0
    slots = []
    digest = sha256()

    def upload(v):
        nonlocal allocated
        if v is None:
            return np.uint64(0)
        raw = np.ascontiguousarray(v,dtype="f4" if v.dtype.kind=="f" else "i4")
        digest.update(raw)
        device = cp.asarray(raw,blocking=True)
        allocated += int(device.nbytes)
        return device

    for layers in plan["layers"][:2]:
        layout = before[position]
        stages = before[position+1:position+1+len(layers)]
        position += 1+len(layers)
        assert layout[0].name=="layout" and len(stages)==len(layers)
        assert all(s[0].name=="apply" for s in stages)
        pool, target = layout[3][1], stages[-1][3][1]
        count = int(layout[1][1])
        assert width == layers[0].n and count in (1,32)
        assert pool.size>=width*count*16 and target.size == count*layers[-1].rows*16
        calls.append(layout)
        total_rows = sum(m.rows for m in layers)
        kept = arithmetic = high = 0
        for step in layers:
            replaced += 4*(len(step.ptr)+len(step.col)*(1+(step.scale is not None)))
        for j,offset,ptr,col,scale in compact(np,layers,count):
            n = len(ptr)-1
            kept += n
            arithmetic += len(col)-n + (0 if scale is None else int(np.count_nonzero(scale!=1)))
            if offset is None and vector:
                args = pool,target,upload(four(np,ptr,col)),np.int32(n),np.int32(width)
                calls.append((gather,((n*4+255)//256,count),(256,),args))
                continue
            if offset is not None:
                assert offset >= count*width
                assert np.abs(col).max()<=offset
                high = offset+(count-1)*width+n
                assert high*16<=pool.size
            final = offset is None
            args = (pool,target if final else pool,upload(ptr),upload(col),upload(scale),
                    np.int32(n),np.int32(width),np.int32(n if final else width),np.int32(offset or 0))
            calls.append((stages[j][0],((n*16+255)//256,count),(256,),args))
        assert arithmetic == sum(m.ops for m in layers)
        copies = total_rows-kept
        saved = 2*copies*count*16*4
        skipped += saved
        slots.append(dict(blocks=count,copies_skipped_per_block=copies,
                          retained_ops_per_lane=arithmetic,logical_bytes_eliminated=saved,
                          pool_high_water_bytes=high*64,stars_per_block=layers[-1].rows))
    assert position==len(before)
    info = dict(vector=vector,slots=slots,logical_bytes_eliminated=skipped,
                extra_allocated_bytes=allocated,extra_numerical_bytes=0,
                replaced_table_bytes=replaced,table_bytes_delta=allocated-replaced,
                original_calls=len(before),calls=len(calls),table_sha256=digest.hexdigest())
    return calls,info
