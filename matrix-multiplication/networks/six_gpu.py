"""Full six-label GEMM. CPU constructs index plans, all timed data lives on GPU."""
from timing import HERE,cp,np,measure,guard,digest
from pathlib import Path
from itertools import product
import argparse


S=range(3)
BITS=list(product((0,1),repeat=3))
ORDER=((1,2),(2,0),(1,0))


def edges(c):
    p=(-1)**sum(c)
    x=[c[s-1]^c[(s+1)%3] for s in S]
    return [(2*s+x[s],2*((s+p)%3)+1-x[(s+p)%3])[::p] for s in S]


def grid(t):
    # A live point forces at most one omission at home and one away per slot.
    pts=np.indices((t+2,)*6,dtype=np.int8).reshape(6,-1)
    keep=np.ones(pts.shape[1],bool)
    for s in S:
        own=(pts[2*s:2*s+2]==s).sum(0,dtype='i1')
        keep&=(own<=1)&((pts==s).sum(0,dtype='i1')-own<=1)
    pts=pts[:,keep].copy()
    assert pts.shape[1]==sum(a*(t-1)**i for i,a in enumerate([16,168,372,312,114,18,1]))
    return pts


def addresses(s,t,pts):
    a,b=ORDER[s]
    idx=np.zeros((pts.shape[1],8),np.int32)
    for l,c in enumerate(BITS):
        h=edges(c)
        v=np.full(len(idx),c[a],np.int32)
        ok=np.ones(len(v),bool)
        for pos,j in enumerate(h[a]+h[b]):
            if pos==2:
                v=2*v+c[b]
            y=pts[j]
            ok&=y!=s
            v=v*(t+1)+y-(y>s)
        sign=-1 if s!=2 and sum(c)%2 and c[0]^c[2] else 1
        idx[:,l]=np.where(ok,sign*(1+v),0)
    assert (idx!=0).any(1).all() and np.abs(idx).max()<=4*(t+1)**4
    return idx


def weights(t):
    z=t-1
    yield 'positive',[-t-1]+[1]*(t+1)
    if t%2==0:
        yield 'unit',[(-1)**j for j in range(t+2)]
    else:
        yield 'dyadic',[-2,1,1]+[1]*(z//2)+[-1]*(z//2)
    yield 'heavy',[-z,-z,z]+[1]*z
    m=min(range(1+t%2,z+1,2), key=lambda j:abs(j-z**0.5))
    yield 'root',[-m,-m,m]+[1]*((z+m)//2)+[-1]*((z-m)//2)


def column(w,s,h):
    p=3-s-h
    t=len(w)-2
    M=np.zeros((t+2,t))
    for i,v in enumerate([h]+list(range(3,t+2))):
        if s<p:
            M[v,i],M[p,i]=1,-w[v]/w[p]
        else:
            M[v,i],M[p,i]=1/w[v],-1/w[p]
    assert np.max(abs(np.array(w)@M))<1e-10
    return np.delete(M,s,axis=0)


def run(args):
    t,k=args.t,args.k
    n=2*t*t*k
    if t not in range(2,9) or k not in (16,32,64,128,256) or n>6144:
        raise ValueError((t,k))
    r=sum(a*(t-1)**i for i,a in enumerate([16,168,372,312,114,18,1]))
    if r*k*k>950_000_000:
        raise MemoryError('oversize dense point buffers')
    meta=guard(18)
    meta.update(t=t,k=k,points=r,sources={p.name:digest(p) for p in [Path(__file__),HERE/'six.cu']})
    src=(HERE/'six.cu').read_text()
    mod=cp.RawModule(code=src,options=('--fmad=false',))
    ax,pack,collect,s1,finish=[mod.get_function(s) for s in ('axis_map','encode','collect','s1','finish')]
    a,b,out=[cp.empty((n,n),'f4') for _ in S]
    kk=k*k
    x,y,z=[cp.empty((r,k,k),'f4') for _ in S]
    u,v=[cp.empty(4*(t+1)**4*kk,'f4') for _ in range(2)]
    pts=grid(t)
    enc=[cp.asarray(addresses(s,t,pts)) for s in (0,1)]
    idx=addresses(2,t,pts)
    flat=idx.ravel()
    valid=np.flatnonzero(flat).astype('i4')
    perm=valid[np.argsort(flat[valid],kind='stable')]
    rows=flat[perm]-1
    sources=perm//8
    starts=cp.asarray(np.r_[0,np.cumsum(np.bincount(rows,minlength=4*(t+1)**4))],dtype='i4')
    terms=cp.asarray(sources)
    del idx,flat,valid,perm,rows
    q=2*t*t
    def launch(fn,nt,*arg):
        assert nt%128==0 and nt < 2**31
        fn((nt//128,),(128,),arg)
    def build(w):
        assert sum(w)==0 and min(map(abs,w))>0
        mult=cp.asarray(np.array(w)[pts].prod(0)[sources],dtype='f4')
        plan=[]
        for s in S:
            dims=[2,t,t,2,t,t,kk]
            seq=[]
            for j,d in enumerate((1,2,4,5)):
                h=ORDER[s][j//2]
                M=column(w,s,h)
                start=int(np.prod(dims))
                inner=int(np.prod(dims[d+1:]))
                dims[d]+=1
                end=int(np.prod(dims))
                nt=start if s==2 else end
                seq.append((nt,cp.asarray(np.ascontiguousarray(M.T if s==2 else M),dtype='f4'),
                            np.int32(nt),np.int32(inner),np.int32(t),np.int32(s==2)))
            plan.append(seq[::-1] if s==2 else seq)
        def apply(s):
            src,dst=u,v
            for nt,*kw in plan[s]:
                launch(ax,nt,src,dst,*kw)
                src,dst=dst,src
        def cycle():
            for s,data,dst in ((0,a,x),(1,b,y)):
                u[:n*n].reshape(q,q,k,k)[:]=data.reshape(q,k,q,k).transpose(0,2,1,3)
                apply(s)
                launch(pack,r*kk,u,dst,enc[s],np.int32(kk))
            cp.matmul(x,y,out=z)
            launch(collect,u.size,z,u,starts,terms,mult,np.int32(kk))
            apply(2)
            out.reshape(q,k,q,k)[:]=u[:n*n].reshape(q,q,k,k).transpose(0,2,1,3)
        return cycle
    h=n//2
    sx,sy,sz=[buf.ravel()[:7*h*h].reshape(7,h,h) for buf in (x,y,z)]
    def strassen():
        launch(s1,h*h,a,b,sx,sy,np.int32(h))
        cp.matmul(sx,sy,out=sz)
        launch(finish,h*h,sz,out,np.int32(h))
    methods={'cublas':lambda:cp.matmul(a,b,out=out),'strassen1':strassen}
    meta['weights']=dict(weights(t))
    for name,w in meta['weights'].items():
        methods[name]=build(w)
    measure(methods,a,b,out,args.seed,args.kind,args.rounds,meta,args.output)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('t',type=int)
    p.add_argument('k',type=int)
    p.add_argument('seed',type=int)
    p.add_argument('output',type=Path)
    p.add_argument('--rounds',type=int,default=6)
    p.add_argument('--kind',default='normal')
    run(p.parse_args())
