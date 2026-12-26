"""Run the routed, pruned six-coordinate circuit with streamed point products.

Compile once per digit order. All linear maps are explicit signed sparse
matrices on tile positions. Stages with nonunit coefficients keep their
scales. The output is the transpose of the entire Z schedule. No sparse
multiplication library or dense change of basis is needed at execution.
"""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

NET = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(NET))
import heavy
from cycle_eight import AXES, CODES, OMIT, ORDER, orientation
from cycle_alias import addresses, sign
from cycle_prune import PASSES

I = np.int32


@dataclass
class Map:
    """CSR with one-based signed columns. Coefficients are positive magnitudes."""
    n: int
    ptr: np.ndarray
    col: np.ndarray
    scale: object = None

    @property
    def rows(self):
        return len(self.ptr)-1

    @property
    def ops(self):
        return len(self.col)-self.rows + (0 if self.scale is None else
                                          int(np.count_nonzero(self.scale != 1)))

    def reverse(self):
        src = np.abs(self.col)-1
        idx = np.argsort(src, kind='stable')
        cols = np.repeat(np.arange(1, self.rows+1, dtype=I), np.diff(self.ptr))
        cols[self.col < 0] *= -1
        sizes = np.bincount(src, minlength=self.n)
        assert sizes.min() > 0
        return Map(self.rows, np.r_[0, sizes.cumsum()].astype(I), cols[idx],
                   None if self.scale is None else self.scale[idx])


def rows(n, table, scales=None):
    keep = table != 0
    ptr = np.r_[0, keep.sum(1).cumsum()].astype(I)
    cols = table[keep].astype(I, copy=False)
    assert np.diff(ptr).min() > 0 and np.abs(cols).max() <= n
    return Map(n, ptr, cols, None if scales is None else scales[keep])


def digits(v, n, d):
    return [(v//(d**j)) % d for j in reversed(range(n))]


def live(p):
    # An omitted pair has one home and one foreign coordinate.
    return np.logical_and.reduce([
        (sum((p[j] == s).astype('i1') for j in js) <= 1)
        for s in range(3) for js in ((2*s,2*s+1), tuple(i for i in range(6) if i//2 != s))
    ])


def projections(t, s):
    """Compact both five-coordinate stars of one slot."""
    d = t+2
    anchor = d-1
    pos = np.arange(d**5, dtype=I)
    base = digits(pos, 5, d)
    lookup = []
    num = 0
    for bit in (0,1):
        p = base.copy()
        center = 2*s+bit
        p.insert(center, np.full(len(pos), anchor, dtype=I))
        keep = live(p) & (p[center ^ 1] != s)
        indices = np.zeros(len(pos), dtype=I)
        indices[keep] = num + np.arange(1, keep.sum()+1, dtype=I)
        num += int(keep.sum())
        lookup.append(indices)
    return lookup, num


def digit_maps(t, s, raw, w):
    """Trace surviving wires through the four passes, back to input tiles."""
    d, m = t+2, -int(w[0])
    needed = raw
    stages = []
    for axis in reversed(PASSES[s]):
        h = ORDER[s][axis//2]
        pivot = 3-s-h
        unit = d**(3-axis)
        sym = needed//unit % d
        take = sym == pivot
        dst = np.flatnonzero(take)
        base = needed[take] - pivot*unit
        sources = base[:,None] + unit*np.array([h,*range(3,d)], dtype=I)
        prev = np.unique(np.concatenate([needed[~take], sources.ravel()]))
        lookup = np.zeros(4*d**4, dtype=I)
        lookup[prev] = np.arange(1, len(prev)+1, dtype=I)
        if s < pivot:
            # The ordinary subtotal has one scale. The exceptional digit
            # has the same magnitude as the pivot and is added afterwards.
            subtotal = lookup[sources[:,1:]] * -np.sign(w[pivot])*np.sign(w[3:])
            first = np.arange(1,len(prev)+1,dtype=I)
            q = Map(len(prev), np.r_[np.arange(len(prev)+1),
                       len(prev)+(t-1)*np.arange(1,len(dst)+1)].astype(I),
                    np.concatenate([first, subtotal.ravel()]).astype(I))
            nxt = np.zeros((len(needed),2),dtype=I)
            nxt[~take,0] = lookup[needed[~take]]
            nxt[take,0] = lookup[sources[:,0]] * -np.sign(w[pivot]*w[h])
            nxt[take,1] = len(prev) + np.arange(1,len(dst)+1,dtype=I)
            scales = np.ones_like(nxt, dtype=np.float64)
            scales[take,1] = 1/m
            stages.append(rows(q.rows, nxt, scales))
            stages.append(q)
        else:
            # Stripped D column. Its powers of m live in the wire map.
            nxt = np.zeros((len(needed), t), dtype=I)
            nxt[~take,0] = lookup[needed[~take]] * np.sign(w[sym[~take]])
            nxt[take] = lookup[sources] * -np.sign(w[pivot])
            stages.append(rows(len(prev), nxt))
        needed = prev
    # Initial address order is by input block bit pair, then four digits.
    side = 2*t*t
    assert len(needed) == side**2
    tile = needed//d**4
    u = [np.maximum(0,x-2) for x in digits(needed,4,d)]
    loc = (tile//2*t*t+u[0]*t+u[1])*side + (tile%2*t*t+u[2]*t+u[3])
    assert np.array_equal(np.sort(loc), np.arange(side**2))
    stages.reverse()
    return stages, loc


def slot(t, s, w, lookup, size):
    d, anchor = t+2, t+1
    nloc = 4*d**4
    table = np.zeros((size,4),dtype=I)
    aliases = []
    # Keys distinguish block address and routed weight exponent (-4,...,4).
    needed = np.zeros(9*nloc, dtype=bool)
    for bit in (0,1):
        center = 2*s+bit
        ids = [c for direction in (1,-1) for c in CODES
               if orientation(c)==direction and center in OMIT[c][s]]
        ix = np.flatnonzero(lookup[bit]).astype(I)
        p = digits(ix,5,d)
        p.insert(center, np.full(len(ix), anchor, dtype=I))
        dst = lookup[bit][ix]-1
        flag = heavy.route(p, s)
        for col,c in enumerate(ids):
            a,b = ORDER[s]
            addr = [p[i] for i in AXES[c][s]]
            key = 2*((c>>a)&1) + ((c>>b)&1)
            ok = np.ones(len(ix),dtype=bool)
            for y in addr:
                key = key*d + y
                ok &= y!=s
            power = flag-sum((y<3).astype(I) for i,y in enumerate(addr) if heavy.dual(s,ORDER[s][i//2]))
            key = key+nloc*(4+power)
            needed[key[ok]] = True
            table[dst[ok],col] = sign(c,s)*(key[ok]+1)

        # The two orientations reuse a pair precisely when the powers match.
        i,j,k,l = np.indices((t-1,t-1,d,d), dtype=I).reshape(4,-1)
        i, j = i+3, j+3
        p,q = addresses(s,bit,anchor,i,j,k,l)
        valid = (k!=s)&(l!=s)&((k!=l)|(k>=3)) & (heavy.route(p,s)==heavy.route(q,s))
        def indices(point):
            key = 0
            for axis,y in enumerate(point):
                if axis != center:
                    key = key*d+y
            result = lookup[bit][key[valid]]-1
            assert result.min()>=0
            return result
        aliases.append((indices(p),indices(q)))

    keys = np.flatnonzero(needed).astype(I)
    raw = np.unique(keys % nloc)
    passes, loc = digit_maps(t,s,raw,w)
    power = keys//nloc-4
    lift = (np.searchsorted(raw, keys%nloc)+1).astype(I)
    scale = np.power(float(-w[0]), power)
    passes.append(Map(len(raw),np.arange(len(keys)+1,dtype=I),lift,
                      scale if np.any(power) else None))
    translate = np.zeros(len(needed)+1, dtype=I)
    translate[keys+1] = np.arange(1,len(keys)+1,dtype=I)
    table = np.sign(table)*translate[np.abs(table)]
    pairs = []
    count = len(keys)
    for bit,(lhs,rhs) in enumerate(aliases):
        pair = table[lhs,:2]
        direction = 1-2*bit
        assert np.all(pair>0)
        assert np.array_equal(np.sort(pair,axis=1),np.sort(table[rhs,2:]*direction,axis=1))
        pairs.append(pair)
        ref = count + np.arange(1, len(lhs)+1,dtype=I)
        table[lhs,0],table[lhs,1] = ref,0
        table[rhs,2],table[rhs,3] = direction*ref,0
        count += len(lhs)
    passes.append(Map(len(keys),np.r_[np.arange(len(keys)+1),
                      len(keys)+2*np.arange(1,count-len(keys)+1)].astype(I),
                      np.concatenate([np.arange(1,len(keys)+1,dtype=I),
                                      *(a.ravel() for a in pairs)])))
    passes.append(rows(count, table))
    return passes, loc


def join(t, lookup, w):
    """Cut only between complete fibres of both Z projections."""
    d = t+2
    low = 0
    # A power-of-d span makes the two test projections contiguous.
    stride = d**4 if t>=12 else d**5
    for begin in range(0,d**6,stride):
        p = np.arange(begin,begin+stride,dtype=I)
        p = p[live(digits(p,6,d))]
        if not len(p):
            continue
        m = []
        for s in range(3):
            indices = []
            for bit in (0,1):
                step = d**(5-2*s-bit)
                indices.append(lookup[s][bit][(p//(step*d))*step+p%step])
            m.append(np.stack(indices, axis=1))
            assert np.all(m[-1].any(1))
        # Z has two separate banks of stars. Both banks are ordered by
        # the first four coordinates. Interleave by prefix in plan().
        first = m[2][m[2]!=0].min()
        assert first == low+1
        top = int(m[2].max())
        m[2] -= (m[2]!=0)*I(low)
        parity = np.ones(len(p), dtype=I)
        for v in digits(p,6,d):
            parity *= np.sign(w[v])
        reverse = rows(top-low, m[2]*parity[:,None]).reverse()
        yield (m[0],m[1],low,reverse)
        low = top


def plan(t):
    """Each map count is derived from the executed graph, before upload."""
    assert t in (4,6,8,10,12,14,16)
    m = 3
    w = np.asarray(heavy.medium(t,m), dtype=I)
    lookups, layers, coords = [], [], []
    for s in range(3):
        lookup, size = projections(t,s)
        stack, loc = slot(t, s, w, lookup, size)
        if s==2:
            # Permute the projected rows so both omissions reduce entirely
            # within the current slab. Only the last layer needs reordering.
            banks = np.stack(lookup, axis=1).reshape(-1)
            perm = banks[banks!=0]-1
            banks[banks!=0] = np.arange(1,size+1,dtype=I)
            lookup = [banks[::2],banks[1::2]]
            last = stack.pop()
            length = np.diff(last.ptr)[perm]
            ptr = np.r_[0,length.cumsum()].astype(I)
            src = np.arange(ptr[-1],dtype=I)+np.repeat(last.ptr[perm]-ptr[:-1],length)
            stack.append(Map(last.n,ptr,last.col[src]))
            stack = [step.reverse() for step in stack[::-1]]
        lookups.append(lookup)
        layers.append(stack)
        coords.append(loc.astype(I))
    slabs = list(join(t,lookups,w))
    assert slabs[-1][2]+slabs[-1][3].rows == layers[2][0].n
    q,r,*ordinary = heavy.cost(t)
    extra = heavy.circuit(t,1)['scales_and_lost_aliases']
    actual = [sum(a.ops for a in stages) for stages in layers]
    assert sum(len(piece[0]) for piece in slabs) == r
    for p in slabs:
        for s in (0,1):
            actual[s] += int(np.count_nonzero(p[s])) - len(p[s])
        actual[2] += p[3].ops
    assert actual == [a+b for a,b in zip(ordinary,extra)], (actual,ordinary,extra)
    return dict(t=t, Q=q, R=int(r), maps=actual, layers=layers, coords=coords, slabs=slabs)


def evaluate(p, a, b, groups):
    """Independent NumPy evaluation of the emitted maps, one slab at a time."""
    def apply(step,v):
        x = v[:,np.abs(step.col)-1] * np.sign(step.col)[None,:,None,None]
        if step.scale is not None:
            x = x * step.scale[None,:,None,None]
        return np.add.reduceat(x, step.ptr[:-1], axis=1)
    q = p['Q']
    u = a.shape[1]//q
    bank = []
    for slot,x in enumerate([a,b]):
        v = x.reshape(len(x),q,u,q,u).transpose(0,1,3,2,4).reshape(len(x),q*q,u,u)
        v = v[:,p['coords'][slot]]
        for stage in p['layers'][slot]:
            v = apply(stage,v)
        bank.append(v)
    nz = len(groups[0])
    z = np.empty((nz,p['layers'][2][0].n,u,u))
    for aidx,bidx,offset,adj in p['slabs']:
        x,y = [apply(rows(v.shape[1],ii),v) for ii,v in zip((aidx,bidx),bank)]
        gates = np.zeros((nz,len(aidx),u,u))
        for group in groups:
            for i,j,k in group:
                gates[k] += x[i] @ y[j]
        z[:,offset:offset+adj.rows] = apply(adj,gates)
    for stage in p['layers'][2]:
        z = apply(stage,z)
    z = z[:,np.argsort(p['coords'][2])]
    return z.reshape(nz,q,q,u,u).transpose(0,1,3,2,4).reshape(nz,q*u,q*u)


CUDA = r"""
#define AREA (U*U)
typedef unsigned long long wide;
extern "C" __global__ void layout(const float* x,float* y,const int* loc,int q,int transpose){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int n=q*U;
    if(i>=n*n)return;
    int addr=loc[i/AREA];
    int j=(addr/q*U+(i/U)%U)*n+(addr%q)*U+i%U;
    wide start=(wide)blockIdx.y*n*n;
    if(transpose)y[start+j]=x[start+i];
    else y[start+i]=x[start+j];
}
extern "C" __global__ void apply(const float* x,float* y,const int* ptr,const int* col,
    const float* scale,int rows,int nin,int nout,int offset){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=rows*AREA)return;
    wide src=(wide)blockIdx.y*nin*AREA+i%AREA;
    int first=ptr[i/AREA], last=ptr[i/AREA+1];
    float sum;
    for(int k=first;k<last;k++){
        int key=col[k];
        float v=x[src+(abs(key)-1)*AREA];
        if(key<0)v=-v;
        if(scale && scale[k]!=1.0f)v*=scale[k];
        if(k==first)sum=v;
        else sum+=v;
    }
    y[((wide)blockIdx.y*nout+offset)*AREA+i]=sum;
}
extern "C" __global__ void join(const float* stars, float* y,const int* idx,int count,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count*AREA)return;
    wide src=(wide)blockIdx.y*n*AREA+i%AREA;
    int a=idx[2*(i/AREA)], b=idx[2*(i/AREA)+1];
    float value=stars[src+((a?a:b)-1)*AREA];
    if(a && b)value+=stars[src+(b-1)*AREA];
    y[(wide)blockIdx.y*count*AREA+i]=value;
}
extern "C" __global__ void dots(const float* x,const float* y,float* z,const int* paths,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count*AREA)return;
    int o=blockIdx.y;
    wide pitch=(wide)count*AREA;
    float sum;
    #pragma unroll
    for(int k=0;k<2;k++){
        int left=paths[4*o+2*k],right=paths[4*o+2*k+1];
        if(left<0)break;
        wide row=left*pitch+(i/U)*U, col=right*pitch+(i/AREA)*AREA+i%U;
        float v=x[row]*y[col];
        #pragma unroll
        for(int r=1;r<U;r++)v+=x[row+r]*y[col+U*r];
        if(k)sum+=v;
        else sum=v;
    }
    z[o*pitch+i]=sum;
}
"""


def build(cp, np, a, b, c, groups, plan):
    """Bind a reusable stream of FP32 calls. No allocations in run()."""
    q = plan['Q']
    u, rem = divmod(a.shape[-1],q)
    assert not rem and 0<u<=64
    buffers = (a,b,c)
    blocks = list(map(len, buffers))
    area = u*u
    layers = plan['layers']
    star_sizes = [layers[0][-1].rows,layers[1][-1].rows,layers[2][0].n]
    table = np.full((len(c),4),-1,dtype=I)
    assert len(groups)<=2
    for k,passes in enumerate(groups):
        for left,right,o in passes:
            assert table[o,2*k]==-1
            table[o,2*k:2*k+2]=left,right
    assert (table[:,:2]>=0).all()
    code = '#define U '+str(u)+'\n'+CUDA
    module = cp.RawModule(code=code)
    module.compile()
    sizes = [n*count*area for n,count in zip(star_sizes,blocks)]
    peak = max(count*max([q*q]+[k.rows for k in stack[:-1]])*area
               for count,stack in zip(blocks,layers))
    slab_limit = max(len(p[0]) for p in plan['slabs'])
    scratch = max(peak*2,slab_limit*sum(blocks)*area)
    # Slabs are consumed in order. They share scratch with both map passes.
    total = 4*(sum(sizes)+scratch)
    if total > cp.cuda.runtime.memGetInfo()[0]:
        raise MemoryError(f'Weighted arrays require {total/2**30:.2f} GiB plus addresses')
    stars = [cp.empty(n, 'f') for n in sizes]
    stage = cp.empty(scratch,'f')
    pool = (stage[:peak],stage[peak:2*peak])
    calls = []
    kernels = {key:module.get_function(key) for key in ('layout','apply','join','dots')}

    def upload(arr):
        nonlocal total
        if arr is None:
            return np.uint64(0)
        data = cp.asarray(arr, dtype='f' if arr.dtype.kind=='f' else 'i', blocking=True)
        total += data.nbytes
        return data

    def emit(name, count, length, *args):
        calls.append((kernels[name], ((int(length)*area+255)//256,count), (256,), args))

    def apply(step, count, x, y, offset=0, pitch=None):
        emit('apply',count,step.rows,x,y,upload(step.ptr),upload(step.col),upload(step.scale),
             I(step.rows),I(step.n),I(pitch or step.rows),I(offset))

    for s in (0,1):
        count = blocks[s]
        emit('layout',count,q*q,buffers[s],pool[0],upload(plan['coords'][s]),I(q),I(0))
        src = pool[0]
        for j,step in enumerate(layers[s]):
            dst = stars[s] if j==len(layers[s])-1 else pool[(j+1)%2]
            apply(step,count,src,dst)
            src = dst
    table = upload(table)
    offsets = np.cumsum([0,*blocks])*slab_limit*area
    x,y,z = (stage[i:j] for i,j in zip(offsets,offsets[1:]))
    for p0,p1,offset,adj in plan['slabs']:
        gates = len(p0)
        for s,indices,dest in ((0,p0,x),(1,p1,y)):
            emit('join',blocks[s],gates,stars[s],dest,upload(indices),I(gates),I(star_sizes[s]))
        emit('dots',len(c),gates,x,y,z,table,I(gates))
        apply(adj,len(c),z,stars[2],offset,star_sizes[2])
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
