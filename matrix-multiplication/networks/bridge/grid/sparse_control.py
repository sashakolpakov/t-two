"""Shared depth-eight Strassen on the permuted 16-cycle, with fused last split.

Outer signed maps are those in signed.py. One 64-thread block handles a
16-by-16 parent at all positions around the cycle. Each rectangle owns
two A and two B tiles. Its four products give two singleton outputs, the
last part of a double, and the first part of the next double.
"""
import signed
from sparse_join import tour

COUNTS = (32, 32, 48)
TABLE_BYTES = 16*7*4
CAP = 7*2**30


def schedule(size, depth):
    if depth < 1 or size != 8 << depth:
        raise ValueError("the fused sparse split requires 8 by 8 leaves")
    for prefix in range(depth):
        tail = depth-1-prefix
        steps = [0]*prefix + [1]*(tail % 2) + [2]*(tail//2)
        side, gates, layers = size, 1, []
        for step in steps:
            side >>= step or 1
            gates *= 7**step
            layers.append((step, side, gates))
        amount = TABLE_BYTES + 4*sum(COUNTS)*sum(u*u*g for _,u,g in layers)
        if amount <= CAP:
            assert side == 16 and gates*7**prefix == 7**(depth-1)
            return layers, amount
    raise MemoryError("no prefix meets the sparse scratch allowance")


BODY = r"""
extern "C" __global__ void cycle_control(const float* __restrict__ a,
    const float* __restrict__ b, float* __restrict__ c, const int* __restrict__ table) {
    __shared__ float x[4][7][64];
    const int i=threadIdx.x, r=i/8, j=i%8;
    const int pitch=PITCH;
    const int p=blockIdx.x*256+r*16+j;
    float first[7]={},carry[7]={};
    #pragma unroll 1
    for (int k=0;k<16;++k) {
        const int* row=table+7*k;
        PREPARE
        __syncthreads();
        float diag[7],ad[7],bc[7];
        #pragma unroll
        for (int h=0;h<7;++h) {
            float ac,bd,u,v;
            #pragma unroll
            for (int t=0;t<8;++t) {
                float l0=x[0][h][r*8+t], l1=x[1][h][r*8+t];
                float r0=x[2][h][t*8+j], r1=x[3][h][t*8+j];
                if (!t) {
                    ac=l0*r0; u=l0*r1; v=l1*r0; bd=l1*r1;
                } else {
                    ac+=l0*r0; u+=l0*r1; v+=l1*r0; bd+=l1*r1;
                }
            }
            ad[h]=u;
            bc[h]=v;
            if (k) diag[h]=__fadd_rn(carry[h],ac);
            else first[h]=ac;
            carry[h]=bd;
        }
        RECOVER
        // The next rectangle must not overwrite a bank while another warp reads it.
        __syncthreads();
    }
    #pragma unroll
    for (int h=0;h<7;++h) first[h]=__fadd_rn(carry[h],first[h]);
    CLOSE
}
"""


def last_level(parents):
    offsets = list(signed.offsets(1,8))
    prepare = []
    for bank, rows in enumerate((signed.LEFT,signed.LEFT,signed.RIGHT,signed.RIGHT)):
        src = 'a' if bank<2 else 'b'
        values = [f'f{bank}_{q}' for q in range(4)]
        for name,offset in zip(values,offsets,strict=True):
            prepare.append(f'const float {name}={src}[row[{bank}]*pitch+p+{offset}];')
        for h,row in enumerate(rows):
            prepare.append(f'x[{bank}][{h}][i]={signed.expression(row,values)};')

    def recover(name,slot):
        values = [f'{name}[{h}]' for h in range(7)]
        return '\n'.join(f'c[{slot}*pitch+p+{offset}]={signed.expression(row,values)};'
                         for row,offset in zip(signed.OUT,offsets,strict=True))

    output = '\n'.join([recover('ad','row[5]'),recover('bc','row[6]'),
                        'if (k) {',recover('diag','row[4]'),'}'])
    assert 48*parents*256 < 2**31
    return (BODY.replace('PITCH',str(parents*256)).replace('PREPARE','\n'.join(prepare))
            .replace('RECOVER',output).replace('CLOSE',recover('first','table[4]')))


def program(size,depth):
    layers, amount = schedule(size,depth)
    parents = layers[-1][2] if layers else 1
    source = [signed.maps(step,u,g,COUNTS) for step,u,g in layers]
    return '\n'.join(source+[last_level(parents)]),layers,amount


def build(cp,np,a,b,c,groups,depth):
    """Bind the exact 32/32/48 block cycle and return (execute, scratch_bytes)."""
    arrays = a,b,c
    size = a.shape[-1]
    if any(x.shape != (count,size,size) or x.dtype != np.float32 or
           not x.flags.c_contiguous for x,count in zip(arrays,COUNTS,strict=True)):
        raise ValueError("expected the contiguous FP32 16-cycle arrays")
    route = tour(groups)
    assert len(route)==16
    table = cp.asarray(route,dtype=np.int32)
    assert table.nbytes == TABLE_BYTES
    source,layers,amount = program(size,depth)
    module = cp.RawModule(code=source)
    kernels = {"cycle_control":module.get_function("cycle_control")}
    arena = cp.empty((amount-TABLE_BYTES)//4,dtype=np.float32)
    pos = 0
    buffers = [arrays]
    for step,u,g in layers:
        for name in ("pack","recover"):
            label = f"{name}_{step}_{u}"
            kernels[label] = module.get_function(label)
        level = []
        for count in COUNTS:
            length = count*g*u*u
            level.append(arena[pos:pos+length])
            pos += length
        buffers.append(tuple(level))
    assert pos == arena.size

    calls = []
    threads = signed.THREADS

    def recurse(index):
        aa,bb,cc = buffers[index]
        if index==len(layers):
            parents = layers[-1][2] if layers else 1
            calls.append((kernels["cycle_control"],(parents,),(64,),(aa,bb,cc,table)))
            return
        step,u,g = layers[index]
        x,y,z = buffers[index+1]
        work = u*u*(g//7**step)
        for gate in range(1 if step else 7):
            which = np.int32(gate)
            pack = ((COUNTS[0]*work+threads-1)//threads,)
            recover = ((COUNTS[2]*work+threads-1)//threads,)
            calls.append((kernels[f"pack_{step}_{u}"],pack,(threads,),(aa,bb,x,y,which)))
            recurse(index+1)
            calls.append((kernels[f"recover_{step}_{u}"],recover,(threads,),(z,cc,which)))

    recurse(0)

    def execute():
        for kernel,grid,block,args in calls:
            kernel(grid,block,args)
    return execute,amount
