"""Bind resident FP32 CuPy arrays to the two optimized A6000 schedules."""
from pathlib import Path
from collections import defaultdict
from contextlib import contextmanager
import sys

HERE=Path(__file__).resolve().parent
NET=HERE.parent


def cycle_slots(left,right):
    """Recover the common cycle from the two ordered lists of block coordinates."""
    left,right=list(map(tuple,left)),list(map(tuple,right))
    def rows(edges):
        if len(edges)!=32 or len(set(edges))!=32:
            raise ValueError("expected 32 distinct blocks per factor")
        result=defaultdict(set)
        for i,j in edges:
            result[i].add(j)
        if set(result)!=set(range(16)) or any(len(v)!=2 for v in result.values()):
            raise ValueError("each of the 16 rows must have two neighbors")
        return result
    a,b=rows(left),rows(right)
    incoming=rows([(h,i) for i,h in left])
    rows([(j,h) for h,j in right])
    row=[0]
    inner=sorted(a[0])
    if set(incoming)!=set(b):
        raise ValueError("inner labels do not agree")
    while len(row)<16:
        nxt,=incoming[inner[-1]]-{row[-1]}
        if nxt in row:
            raise ValueError("support splits into shorter cycles")
        row.append(nxt)
        h,=a[nxt]-{inner[-1]}
        inner.append(h)
    if inner.pop()!=inner[0] or len(set(inner))!=16:
        raise ValueError("left support is not a single cycle")
    col=[]
    for i,h in enumerate(inner):
        choices=b[h]&b[inner[i-1]]
        if len(choices)!=1:
            raise ValueError("right support does not follow the left cycle")
        col.extend(choices)
    if len(set(col))!=16:
        raise ValueError("column labels do not form a permutation")
    dest=sorted({(i,j) for i,h in left for j in b[h]})
    if len(dest)!=48:
        raise ValueError("expected three output blocks per row")
    def slots(edges,x,y,degree):
        lookup={v:t for t,v in enumerate(edges)}
        return [lookup[x[i],y[(i+d)%16]] for d in range(degree) for i in range(16)]
    return dest,slots(left,row,inner,2)+slots(right,inner,col,2)+slots(dest,row,col,3)


def _check(a,b,out,shapes):
    import cupy as cp
    if cp.cuda.get_current_stream().ptr!=0:
        raise ValueError("use the default CUDA stream")
    if not __debug__:
        raise RuntimeError("checks must be enabled")
    intervals=[]
    for v,shape in zip((a,b,out),shapes,strict=True):
        if (not isinstance(v,cp.ndarray) or v.dtype!=cp.float32 or not v.flags.c_contiguous
                or v.shape!=shape or v.device.id!=cp.cuda.runtime.getDevice()):
            raise ValueError(f"expected contiguous FP32 {shape} on the current GPU")
        intervals.append((v.data.ptr,v.data.ptr+v.nbytes))
    if any(l1<r2 and l2<r1 for (l1,r1) in intervals[:2] for l2,r2 in intervals[2:]):
        raise ValueError("output overlaps an input")
    return cp


@contextmanager
def dense(a,b,out):
    """Yield a parameterless multiplication on bound arrays. All maps rerun every call."""
    import fixed
    import tiles
    import overlap
    from paired import LeafLibrary
    n=len(a)
    if n not in (5120,10240):
        raise ValueError("supported dense orders are 5120 and 10240")
    cp=_check(a,b,out,[(n,n)]*3)
    raw,plan,kernels,counts=fixed.scale(n)
    lib=LeafLibrary()
    try:
        p=cp.empty(plan['buffers']['tmp0']//4,'f')
        arrays=(a,b,out,p)+tuple(cp.empty((tiles.R,n//20,n//20),'f') for _ in range(3))
        module=cp.RawModule(code=raw['d2.cu'].decode(),options=('--fmad=false',))
        def kernel(name,*args):
            return tiles.task(module.get_function(name),(n//20)**2//128,128,args)
        first=[kernel('front0',a,out),kernel('front1',b,out)]
        final=kernel('finish',p,out)
        adj=[]
        offset=0
        for i,count in enumerate(counts):
            adj.append(kernel(f'adj{i}',arrays[-1][offset:],p))
            offset+=count
        saved=tiles.N,tiles.K,tiles.Q,tiles.packed
        try:
            fixed.set_size(n)
            prep=[tiles.build(cp,'pack',s,arrays,kernels,counts,64) for s in (0,1)]
        finally:
            tiles.N,tiles.K,tiles.Q,tiles.packed=saved
        worker=overlap.plan(cp,lib,arrays,84,counts,adj,2,True)
        yield tiles.sequence(first+prep+[worker,final])
    finally:
        cp.cuda.Stream.null.synchronize()
        lib.close()


@contextmanager
def sparse(a,b,out,left,right):
    """Yield a one-level signed product and the sorted output block coordinates."""
    import numpy as np
    compact=str(NET/'sparse/compact')
    if compact not in sys.path:
        sys.path.insert(0,compact)
    import cyclic
    import tuned
    from screen import call
    dest,indices=cycle_slots(left,right)
    w=a.shape[-1]
    if w not in (1024,2048):
        raise ValueError("supported sparse widths are 1024 and 2048")
    cp=_check(a,b,out,[(32,w,w),(32,w,w),(48,w,w)])
    side=w//2
    table=cp.asarray(indices,dtype='i')
    x,y,z=[cp.empty((len(v),7,side,side),'f') for v in (a,b,out)]
    module=cp.RawModule(code=cyclic.code(w,1,True))
    prep,post=[module.get_function(n) for n in ('prepare','recover')]
    start=len(tuned.configs)
    try:
        mult=cyclic.mult(cp,x,y,z,side,7,True)
        k=np.int32(side)
        def run():
            prep((side*side//256,32),(256,),(a,b,x,y,k,table))
            mult()
            post((side*side//256,48),(256,),(z,out,k,table))
        launch=tuned.capture(cp,run)
        owned=tuned.configs[start:]
        del tuned.configs[start:]
        yield launch,dest
    finally:
        cp.cuda.Stream.null.synchronize()
        if 'owned' not in locals():
            owned=tuned.configs[start:]
            del tuned.configs[start:]
        for cfg in owned:
            cfg.close()
            call("Destroy",cfg.handle)
