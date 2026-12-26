"""Exact §16 finite selector at 10,240. No fallback to a different core.

Keep the six banks of projected sums, create and consume a slab of
point products, and reduce both test projections in the prescribed order.
The index table factors through the first four exceptional/ordinary types.
"""
import argparse
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
from time import perf_counter
import selected
from selected import ag
import run
import signed

N=10240
ROUNDS=4


def choice():
    spec=selected.dense(N)
    assert spec['split']==0 and spec['core']==N and (spec['t'],spec['m'],spec['leaf'])==(32,5,5)
    count=ag.counts(1,spec['t'],spec['leaf'])
    assert count['m']==spec['m'] and count['weighted']['ops']==spec['ops']
    price,depth=selected.cycle_bound.reference(N,6)
    assert price==count['signed']['ops'] and count['depth']==10
    return spec,count


def syntax(np,stream,t,w):
    """For each prefix type build the live suffix table and both adjoints."""
    d=t+2
    p=np.arange(d**4,dtype='i')
    head=stream.digits(p,4,d)
    key=sum(np.minimum(v,3)*4**(3-j) for j,v in enumerate(head))
    sign=np.prod([np.sign(w[v]) for v in head],axis=0)
    meta=np.column_stack([sign*(1+key),*((p//(d**(4-j)))*d**(3-j)+p%d**(3-j)
                                           for j in range(4))]).astype('i')
    v=np.arange(256*d*d,dtype='i')
    a,b=stream.digits(v%(d*d),2,d)
    full=stream.digits(v//(d*d),4,4)+[a,b]
    mask=stream.live(full)
    live=mask.reshape(256,d*d)
    assert live.sum(1)[key].sum()==stream.heavy.cost(t)[1]
    cols=np.zeros((256,2,d,d+1),dtype='i')
    suffix=(v%(d*d)+1)*np.sign(w[a])*np.sign(w[b])
    for j,x in enumerate((b,a)):
        ok=mask & (x!=2)
        row=((v//(d*d))*2+j)*d+x
        ids=np.flatnonzero(ok)
        ids=ids[np.argsort(row[ids],kind='stable')]
        r=row[ids]
        num=np.bincount(r,minlength=512*d)
        offset=np.arange(len(ids))-(num.cumsum()-num)[r]
        out=cols.reshape(-1,d+1)
        out[:,0]+=num
        out[r,1+offset]=suffix[ids]
    return meta,live.astype('i'),cols


def plan(np,stream,t,m):
    w=np.asarray(stream.heavy.medium(t,m),dtype='i')
    meta,live,cols=syntax(np,stream,t,w)
    layers,coords,lookups,sizes,maps=[],[],[],[],[]
    d=t+2
    key=np.abs(meta[:,0])-1
    # Count nonzero slot projections at each point by type, including
    # the last two digits. Slot s contributes if its other digit isn't s.
    v=np.arange(live.size,dtype='i')
    symbols=stream.digits(v//(d*d),4,4)+stream.digits(v%(d*d),2,d)
    q,r,*ordinary=stream.heavy.cost(t)
    for s in range(3):
        lookup,size=stream.projections(t,s)
        stack,loc=stream.slot(t,s,w,lookup,size)
        if s==2:
            stack=[a.reverse() for a in stack[::-1]]
            for j in (0,1):
                assert np.array_equal(lookup[j].reshape(-1,d)>0,cols[key,j,:,0]>0)
        fan=sum((symbols[2*s+j]!=s).astype('i') for j in (0,1))
        count=(fan*live.ravel()).reshape(256,-1).sum(1)[key].sum()
        maps.append(int(sum(a.ops for a in stack)+count-(r if s!=2 else size)))
        layers.append(stack)
        coords.append(loc.astype('i'))
        lookups.extend(lookup)
        sizes.append(size)
        print('Prepared slot',s,'stars',size,'operations',maps[-1],flush=True)
    extra=stream.heavy.circuit(t,1)['scales_and_lost_aliases']
    assert maps==[a+b for a,b in zip(ordinary,extra)]
    return dict(t=t,q=q,maps=maps,layers=layers,coords=coords,sizes=sizes,
                meta=meta,live=live,cols=cols,lookups=lookups)


KERNEL=r"""
// One warp per grid point. Lane r*U+c forms one entry of each
// operand once. Shuffles supply a whole row and column to its consumers.
#define DD (D*D)
__device__ __forceinline__ float read_pair(const float* bank,int a,int b,int j){
    float v=bank[(wide)((a?a:b)-1)*AREA+j];
    if(a && b)v+=bank[(wide)(b-1)*AREA+j];
    return v;
}
extern "C" __global__ void points(const float* x,const float* y,float* z,
   const int* meta,const int* live,const int* x0,const int* x1,
   const int* y0,const int* y1,int first,int length){
    int k=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(k>=length*DD)return;
    const int* m=meta+5*(first+k/DD);
    int h=k%DD;
    if(!live[(abs(m[0])-1)*DD+h])return;
    int j=threadIdx.x%32;
    float a=0,b=0;
    if(j<AREA){
       a=read_pair(x,x0[m[1]*DD+h],x1[m[2]*DD+h],j);
       b=read_pair(y,y0[m[3]*DD+h],y1[m[4]*DD+h],j);
    }
    float total;
    #pragma unroll
    for(int r=0;r<U;r++){
       float l=__shfl_sync(0xffffffff,a,j/U*U+r);
       float right=__shfl_sync(0xffffffff,b,r*U+j%U);
       if(!r)total=l*right;
       else total+=l*right;
    }
    if(j<AREA)z[k*AREA+j]=total;
}
extern "C" __global__ void recover(const float* z,float* bank,const int* meta,
   const int* cols,const int* z0,const int* z1,int first,int length){
    int k=(blockIdx.x*blockDim.x+threadIdx.x)/32, j=threadIdx.x%32;
    if(k>=length*2*D || j>=AREA)return;
    int row=k/(2*D), code=k%(2*D);
    int base=first+row;
    int dst=(code<D?z0:z1)[base*D+code%D];
    if(!dst)return;
    int m=meta[5*base];
    const int* col=cols+((abs(m)-1)*2*D+code)*(D+1);
    float total;
    for(int i=1;i<=col[0];i++){
       int s=col[i];
       float v=z[(row*DD+abs(s)-1)*AREA+j];
       if((s<0)!=(m<0))v=-v;
       if(i==1)total=v;
       else total+=v;
    }
    bank[(wide)(dst-1)*AREA+j]=total;
}
"""


def build(np,cp,stream,p,u,a,b,c):
    d=p['t']+2
    q=p['q']
    assert 0<u<=5 and q*u==a.shape[-1] and d<=34
    code=stream.CUDA.replace('int i=blockIdx.x','wide i=(wide)blockIdx.x').replace(
        'i>=rows*AREA','i>=(wide)rows*AREA').replace('src+(abs(key)-1)*AREA','src+(wide)(abs(key)-1)*AREA')
    module=cp.RawModule(code=f'#define D {d}\n#define U {u}\n'+code+KERNEL)
    module.compile()
    stars=[cp.empty(n*u*u,'f') for n in p['sizes']]
    peak=max([q*q]+[k.rows for st in p['layers'] for k in st[:-1]])
    pitch=max(peak,d**4)
    pool=[cp.empty(pitch*u*u,'f') for _ in range(2)]
    amount=sum(x.nbytes for x in stars+pool)
    calls=[]
    def upload(ar):
        nonlocal amount
        if ar is None:
            return np.uint64(0)
        v=cp.asarray(ar,dtype='f' if ar.dtype.kind=='f' else 'i',blocking=True)
        amount+=v.nbytes
        return v
    def emit(name,n,*args):
        calls.append((module.get_function(name),((n+255)//256,),(256,),args))
    def apply(step,x,y):
        emit('apply',step.rows*u*u,x,y,upload(step.ptr),upload(step.col),upload(step.scale),
             np.int32(step.rows),np.int32(step.n),np.int32(step.rows),np.int32(0))
    for s,arr in enumerate((a,b)):
        emit('layout',q*q*u*u,arr,pool[0],upload(p['coords'][s]),np.int32(q),np.int32(0))
        src=pool[0]
        for j,step in enumerate(p['layers'][s]):
            dst=stars[s] if j+1==len(p['layers'][s]) else pool[(j+1)%2]
            apply(step,src,dst)
            src=dst
    meta,live,cols=map(upload,(p['meta'],p['live'],p['cols']))
    lut=list(map(upload,p['lookups']))
    length=d*d
    for first in range(0,d**4,length):
        args=np.int32(first),np.int32(length)
        emit('points',length*d*d*32,stars[0],stars[1],pool[0],meta,live,*lut[:4],*args)
        emit('recover',length*2*d*32,pool[0],stars[2],meta,cols,*lut[4:],*args)
    src=stars[2]
    for j,step in enumerate(p['layers'][2]):
        dst=pool[j%2]
        apply(step,src,dst)
        src=dst
    emit('layout',q*q*u*u,src,c,upload(p['coords'][2]),np.int32(q),np.int32(1))
    def execute():
        for kernel,grid,block,args in calls:
            kernel(grid,block,args)
    return execute,amount


def verify(data):
    spec,count=choice()
    assert data['source_sha256']==selected.pins() and data['choice']==spec and data['counts']==count
    assert data['maps']==[count[k] for k in ('alpha','beta','gamma')]
    assert data['control']=='signed' and data['candidate']=='weighted'
    assert data['rounds']==ROUNDS and data['seeds']==list(ag.schedule.SEEDS)
    # The common audit checks the unprefixed grid, signed depth, full
    # output replay, paired schedule, precision, hashes and both clocks.
    row=ag.verify(dict(data,source_sha256=ag.pins('signed')))
    text=io.StringIO()
    out=csv.DictWriter(text,fieldnames=row.keys(),lineterminator='\n')
    out.writeheader()
    out.writerow(row)
    return text.getvalue()


def measure(path):
    import numpy as np
    import cupy as cp
    import stream
    spec,count=choice()
    rt=cp.cuda.runtime
    assert run.os.environ['NVIDIA_TF32_OVERRIDE']==run.os.environ['CUPY_TF32']=='0'
    data=dict(start=datetime.now(timezone.utc).isoformat(),q=1,t=spec['t'],leaf=spec['leaf'],
              control='signed',candidate='weighted',seeds=list(ag.schedule.SEEDS),rounds=ROUNDS,
              device=rt.getDeviceProperties(0)['name'].decode(),card=run.os.environ['CUDA_VISIBLE_DEVICES'],
              driver=rt.driverGetVersion(),runtime=rt.runtimeGetVersion(),cupy=cp.__version__,
              numpy=np.__version__,tf32=False,tolerance=ag.TOLERANCE,cases=[],choice=spec,counts=count,
              source_sha256=selected.pins())
    print(spec,flush=True)
    before=perf_counter()
    p=plan(np,stream,spec['t'],spec['m'])
    data.update(plan_ms=1000*(perf_counter()-before),maps=p['maps'],host_peak_bytes=run.peak_rss())
    print('Plan time',data['plan_ms'],flush=True)
    a,b,c=[cp.empty((1,N,N),'f') for _ in range(3)]
    methods,space,build_ms={},{},{}
    for m in ('signed','weighted'):
        before=perf_counter()
        methods[m],space[m]=(signed.build(cp,np,a,b,c,[[(0,0,0)]],count['depth']) if m=='signed'
                             else build(np,cp,stream,p,spec['leaf'],a,b,c))
        cp.cuda.Stream.null.synchronize()
        build_ms[m]=1000*(perf_counter()-before)
        print('Built',m,space[m],'free',rt.memGetInfo()[0],flush=True)
    del p
    for seed in data['seeds']:
        inputs={}
        for name,buf,host in zip('ab',(a,b),ag.schedule.inputs(np,1,N,seed),strict=True):
            inputs[name]=ag.schedule.digest(host)
            buf.set(host)
            del host
        cp.get_default_memory_pool().free_all_blocks()
        ref,norm=ag.bsr.reference(cp,a,b,c,[[(0,0,0)]])
        def check(fn):
            return run.validate(cp,fn,c,ref,norm)
        timed=run.time_pair(cp,methods,ag.orders(seed,'signed',ROUNDS),check)
        data['cases'].append(dict(seed=seed,inputs=inputs,entries=N*N,norm=norm,
                                  build_ms=build_ms,workspace_bytes=space,**timed))
        print(seed,timed['gpu_ms'],flush=True)
        del ref
    data.update(end=datetime.now(timezone.utc).isoformat(),summary=ag.summarize(data))
    print(verify(data))
    with path.open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--output',type=Path)
    mode.add_argument('--check',type=Path)
    args=parser.parse_args()
    if not __debug__ or (args.output and args.output.exists()):
        parser.error('Enable assertions and use a new output path.')
    if args.check:
        print(verify(json.loads(args.check.read_bytes())),end='')
    else:
        measure(args.output)
