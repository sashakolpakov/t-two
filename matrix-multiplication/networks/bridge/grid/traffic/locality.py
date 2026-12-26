"""Reorder independent W16 rows and synchronize neighboring prefixes in batches.

The signed input terms, 4x4 products, cyclic path sums, projected rows and
output maps have exactly the same arithmetic order within each result.
"""
import inspect
from hashlib import sha256

import projection

BATCH=3**4
SHARED=3*18*19*16*4+324*16


def batches(np):
    """Map 6^4 neighborhoods of 3^4 prefixes to the existing W16 address table."""
    import stream
    p=np.arange(18**4,dtype='i')
    # Invert the exact ordering used by projection.tables. A prefix has a
    # live suffix iff it admits the ordinary pair (17,17). All other
    # suffixes can only introduce further exclusions.
    dims=tuple(k for j in projection.TILE for k in (18//j,j))
    old=p.reshape(dims).transpose(0,2,4,6,1,3,5,7).ravel()
    live=stream.live(stream.digits(old,4,18)+[np.full_like(p,17)]*2)
    inverse=np.full_like(p,-1)
    inverse[old[live]]=np.arange(live.sum(),dtype='i')
    ids=inverse.reshape((6,3)*4).transpose(0,2,4,6,1,3,5,7).reshape(-1,BATCH).copy()
    assert ids.shape==(1296,81)
    assert np.array_equal(np.sort(ids[ids>=0]),np.arange(101885))
    return ids


def source():
    """Retain the projection kernel, changing address staging and the loop bound."""
    import stream
    code=projection.KERNEL

    def substitute(old,new):
        nonlocal code
        assert code.count(old)==1
        code=code.replace(old,new)

    substitute('int* __restrict__ cols) {',
               'int* __restrict__ cols, const int* __restrict__ perm) {')
    substitute('const int head=blockIdx.x;',
               'const int head=perm[blockIdx.x]; if(head<0)return;')
    # Uniform return for a wholly pruned block. Other blocks first cache
    # all 324 address tuples following the three floating point planes.
    substitute('    float first[9]',"""
    int4* __restrict__ lookup=(int4*)(s+3*SPAN);
    if(threadIdx.x<324) lookup[threadIdx.x]=pairs[head*324+threadIdx.x];
    __syncthreads();
    float first[9]""")
    substitute('ld.global.v4.s32','ld.shared.v4.s32')
    substitute('"l"(pairs+head*324+g+ii*36)',
               '"r"((unsigned)__cvta_generic_to_shared(lookup+g+ii*36))')
    substitute('if(pairs[head*324+g+i*36].x)','if(lookup[g+i*36].x)')
    # Nonempty W16 rows have 16, 17 or 18 incidences. Never sum padding.
    substitute('    for (int l=1; l<=terms[0]; ++l) {',"""    #pragma unroll 18
    for (int l=1; l<=18; ++l) {
        if(l>16 && l>terms[0]) break;""")
    return "#define U 4\n#define STRIDE 19\n"+stream.CUDA+code


def product(cp,np,previous):
    core=inspect.getclosurevars(previous).nonlocals['middle']
    args=inspect.getclosurevars(core).nonlocals['args']
    lengths=args[-1].get()[...,0]
    assert set(np.unique(lengths))=={0,16,17,18}
    ids=batches(np)
    table=cp.asarray(ids,blocking=True)
    kernel=cp.RawKernel(source(),'cycle',options=('--maxrregcount=96',))
    kernel.max_dynamic_shared_size_bytes=SHARED
    calls=[(*args,table[i]) for i in range(len(ids))]

    def middle():
        for params in calls:
            kernel((BATCH,),(576,),params,shared_mem=SHARED)
    return middle,dict(registers=kernel.num_regs,local=kernel.local_size_bytes,
                       shared=SHARED,threads=576,batches=len(ids),batch=BATCH,
                       live=int((ids>=0).sum()),table_sha256=sha256(ids).hexdigest(),
                       extra_allocated_bytes=ids.nbytes)


def bind(cp,np,plan,register,previous):
    import input_tiling, output_tiling
    old=inspect.getclosurevars(previous).nonlocals
    calls=inspect.getclosurevars(register).nonlocals['calls']
    size=next(i for i,c in enumerate(calls) if c[0].name=='fused')
    before,a=input_tiling.inputs(cp,np,plan,calls[:size])
    before[-1][0].compile()
    middle,b=product(cp,np,previous)
    after,c=output_tiling.bind(cp,np,plan,old['after'],order='local',lanes=16,finish=True)

    def run():
        for fn,dims,block,params in before:
            fn(dims,block,params)
        middle()
        for fn,dims,block,params in after:
            fn(dims,block,params)
    return run,dict(inputs=a,products=b,outputs=c,
                    launches=len(before)+len(after)+b['batches'],
                    extra_table_bytes=sum(d['extra_allocated_bytes'] for d in (a,b,c)))
