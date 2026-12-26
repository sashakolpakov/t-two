"""Stream one value of the first digit at a time, retaining all shared forms.

The first X projection omits digit 0. Its values survive all bands. Every
other projection belongs to just one band. Break Z's transposed CSR rows
at band boundaries, retaining the original ordering of the additions.
"""
import numpy as np
import stream

I=np.int32


def ranges(p):
    """First and final one-based projection address in each band, half-open."""
    d=p['t']+2
    cuts=[]
    for lookup in p['lookups']:
        sizes=np.count_nonzero(lookup.reshape(d,-1),axis=1)
        begin=int(lookup.max())-int(sizes.sum())+1
        cuts.append((begin+np.r_[0,sizes.cumsum()]).astype(I))
    return np.stack(cuts)


def segments(step,cuts):
    """A signed destination says whether the first edge resumes a partial sum."""
    d=len(cuts[0])-1
    span=max(np.diff(cuts,axis=1).max(),1)
    mode=np.empty(step.n,dtype='i1')
    base=np.empty(step.n,dtype=I)
    for y,ends in enumerate(cuts):
        for band,(lo,hi) in enumerate(zip(ends,ends[1:])):
            mode[lo-1:hi-1]=band
            base[lo-1:hi-1]=lo-1-y*span
    items=[[] for _ in range(d)]
    for low in range(0,step.rows,250000):
        high=min(low+250000,step.rows)
        ptr=step.ptr[low:high+1]
        col=step.col[ptr[0]:ptr[-1]]
        key=np.abs(col)-1
        rank=mode[key]
        starts=ptr[:-1]-ptr[0]
        br=np.empty(len(key),bool)
        br[1:]=rank[1:]!=rank[:-1]
        br[starts]=True
        head=np.flatnonzero(br).astype(I)
        at=np.searchsorted(starts,head,side='right')-1
        assert np.all((np.diff(at)>0)|(np.diff(rank[head])>0)), 'Z edges out of band order'
        assign=(head==starts[at])
        dst=np.where(assign,1,-1).astype(I)*(at+low+1)
        length=np.diff(np.r_[head,I(len(col))])
        flat=np.sign(col)*(np.abs(col)-base[key])
        order=np.argsort(rank[head],kind='stable')
        index=np.r_[0,np.bincount(rank[head],minlength=d).cumsum()]
        lens=length[order]
        off=np.r_[I(0),lens.cumsum(dtype=I)]
        packed=flat[np.arange(len(flat),dtype=I)+np.repeat(head[order]-off[:-1],lens)]
        for band,(l,h) in enumerate(zip(index,index[1:])):
            items[band].append((dst[order[l:h]],lens[l:h],packed[off[l]:off[h]]))
    edges=assigns=0
    for chunks in items:
        dest,length,col=[np.concatenate(x) for x in zip(*chunks)]
        assert np.all(np.diff(np.abs(dest))>0)
        ptr=np.r_[I(0),length.cumsum(dtype=I)]
        edges+=len(col)
        assigns+=int(np.count_nonzero(dest>0))
        yield dest,ptr,col
    assert assigns==step.rows and edges==len(step.col)


CORE=r"""
#define DD (D*D)
#define RH ((U<=5)?U:((U+1)/2))
#define CW ((U<=8)?U:5)
#define NR ((U+RH-1)/RH)
#define NC ((U+CW-1)/CW)
__device__ __forceinline__ float pick(const float* src,int a,int b,int pitch,int j){
    float v=src[(wide)((a?a:b)-1)*AREA+j];
    if(a && b)v+=src[(wide)(b-1)*AREA+j];
    return v;
}
extern "C" __global__ void points(const float* x,const float* y,float* z,
  const int* meta,const int* live,const int* x0,const int* x1,const int* y0,
  const int* y1,int first,int n,int xb,int yb,int yc,int xs,int ys){
    int k=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(k>=n*DD)return;
    const int* m=meta+5*(first+k/DD);
    int h=k%DD;
    if(!live[(abs(m[0])-1)*DD+h])return;
    int a=x0[m[1]*DD+h],b=x1[m[2]*DD+h],f=y0[m[3]*DD+h],g=y1[m[4]*DD+h];
    if(b)b+=xs-xb;
    if(f)f-=yb;
    if(g)g+=ys-yc;
    int lane=threadIdx.x%32, row=lane/CW, col=lane%CW;
    float l[NR][NC],r[NR][NC],acc[NR][NC];
    #pragma unroll
    for(int i=0;i<NR;i++){
      #pragma unroll
      for(int j=0;j<NC;j++){
        int p=row+i*RH, q=col+j*CW;
        bool valid=row<RH && p<U && q<U;
        l[i][j]=valid?pick(x,a,b,0,p*U+q):0;
        r[i][j]=valid?pick(y,f,g,0,p*U+q):0;
      }
    }
    #pragma unroll
    for(int k0=0;k0<U;k0++){
      float aa[NR],bb[NC];
      #pragma unroll
      for(int i=0;i<NR;i++)
        aa[i]=__shfl_sync(0xffffffff,l[i][k0/CW],row*CW+k0%CW);
      #pragma unroll
      for(int j=0;j<NC;j++)
        bb[j]=__shfl_sync(0xffffffff,r[k0/RH][j],(k0%RH)*CW+col);
      #pragma unroll
      for(int i=0;i<NR;i++){
        #pragma unroll
        for(int j=0;j<NC;j++){
          if(k0)acc[i][j]+=aa[i]*bb[j];
          else acc[i][j]=aa[i]*bb[j];
        }
      }
    }
    #pragma unroll
    for(int i=0;i<NR;i++){
      #pragma unroll
      for(int j=0;j<NC;j++){
        int p=row+i*RH,q=col+j*CW;
        if(row<RH && p<U && q<U)z[k*AREA+p*U+q]=acc[i][j];
      }
    }
}
extern "C" __global__ void recover(const float* z,float* bank,const int* meta,
   const int* cols,const int* z0,const int* z1,int first,int n,int zb,int zc,int zs){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=n*2*D*AREA)return;
    int k=idx/AREA,j=idx%AREA;
    int row=k/(2*D), code=k%(2*D);
    int base=first+row;
    int dst=(code<D?z0:z1)[base*D+code%D];
    if(!dst)return;
    dst+=(code<D?-zb:zs-zc);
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
extern "C" __global__ void resume(const float* x,float* y,const int* dest,
 const int* ptr,const int* col,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*AREA)return;
    int row=i/AREA,j=i%AREA, d=dest[row],out=(abs(d)-1)*AREA+j;
    int k=ptr[row],end=ptr[row+1];
    float sum;
    if(d<0)sum=y[out];
    else{
        int v=col[k++];
        sum=x[(abs(v)-1)*AREA+j];
        if(v<0)sum=-sum;
    }
    for(;k<end;k++){
        int v=col[k];
        float value=x[(abs(v)-1)*AREA+j];
        if(v<0)value=-value;
        sum+=value;
    }
    y[out]=sum;
}
"""


def build(cp,p,u,a,b,c):
    d=p['t']+2
    q=p['q']
    assert u in (4,5,6,7,8,10) and q*u==a.shape[-1] and d<=34
    code=stream.CUDA.split('extern "C" __global__ void join')[0].replace(
        'int i=blockIdx.x','wide i=(wide)blockIdx.x').replace(
        'i>=rows*AREA','i>=(wide)rows*AREA').replace('src+(abs(key)-1)*AREA','src+(wide)(abs(key)-1)*AREA')
    module=cp.RawModule(code=f'#define D {d}\n#define U {u}\n'+code+CORE)
    module.compile()
    calls=[]
    cuts=ranges(p)
    area=u*u
    # Each tile of X0 survives the whole product. The other five banks
    # occupy just one band each. Reuse space between the numerical phases.
    xs=int(cuts[0,-1])-1
    xr=int(np.max(np.diff(cuts[1])))
    ys=int(np.max(np.diff(cuts[2:4],axis=1)))
    zs=int(np.max(np.diff(cuts[4:],axis=1)))
    xstack,ystack,zstack=p['layers']
    nx,ny,nz=xstack[-1].n,ystack[-1].n,zstack[0].rows
    head=max([q*q]+[a.rows for s in (xstack,ystack) for a in s[:-2]]+
             [a.rows for a in zstack[1:]])
    blocks=[nx,ny,nz,xs+xr,2*ys,2*zs,d**4]
    count=max(sum(blocks),nx+ny+nz+2*head)
    print('Workspace tiles',blocks,'GB',4*count*area/1e9,flush=True)
    arena=cp.empty(count*area,'f')
    offsets=np.cumsum([0,*blocks])*area
    xsrc,ysrc,acc,x,y,z,piece=[arena[i:j] for i,j in zip(offsets,offsets[1:])]
    amount=arena.nbytes
    def upload(v):
        nonlocal amount
        if v is None:
            return np.uint64(0)
        arr=cp.asarray(v,dtype='f' if v.dtype.kind=='f' else 'i',blocking=True)
        amount+=arr.nbytes
        return arr
    def emit(name,n,*args):
        calls.append((module.get_function(name),((int(n)+255)//256,),(256,),args))
    def tables(step):
        return upload(step.ptr),upload(step.col),upload(step.scale)
    def apply(step,src,dst,indices=None,lo=0,hi=None):
        if hi is None:
            hi=step.rows
        if hi==lo:
            return
        ptr,col,scales=indices if indices is not None else tables(step)
        emit('apply',(hi-lo)*area,src,dst,ptr[lo:],col,scales,I(hi-lo),I(step.n),I(hi-lo),I(0))
    pool=[arena[-2*head*area:-head*area],arena[-head*area:]]
    assert count-2*head>=nx
    for slot,arr,dest,stack in ((0,a,xsrc,xstack),(1,b,ysrc,ystack)):
        emit('layout',q*q*area,arr,pool[0],upload(p['coords'][slot]),I(q),I(0))
        src=pool[0]
        for j,step in enumerate(stack[:-1]):
            dst=dest if j+2==len(stack) else pool[(j+1)%2]
            apply(step,src,dst)
            src=dst
    xt,yt=tables(xstack[-1]),tables(ystack[-1])
    apply(xstack[-1],xsrc,x,xt,0,xs)
    meta,live,cols=map(upload,(p['meta'],p['live'],p['cols']))
    lut=list(map(upload,p['lookups']))
    for band,(dest,ptr,col) in enumerate(segments(zstack[0],cuts[4:])):
        starts=cuts[:,band]-1
        ends=cuts[:,band+1]-1
        apply(xstack[-1],xsrc,x[xs*area:],xt,int(starts[1]),int(ends[1]))
        for bit in (0,1):
            apply(ystack[-1],ysrc,y[ys*bit*area:],yt,int(starts[2+bit]),int(ends[2+bit]))
        for first in range(band*d**3,(band+1)*d**3,d**2):
            emit('points',d**4*32,x,y,piece,meta,live,*lut[:4],I(first),I(d*d),
                 *map(I,starts[1:4]),I(xs),I(ys))
            emit('recover',2*d**3*area,piece,z,meta,cols,*lut[4:],I(first),I(d*d),
                 *map(I,starts[4:]),I(zs))
        emit('resume',len(dest)*area,z,acc,upload(dest),upload(ptr),upload(col),I(len(dest)))
    assert count-2*head>=nx+ny+nz
    src=acc
    for j,step in enumerate(zstack[1:]):
        dst=pool[j%2]
        apply(step,src,dst)
        src=dst
    emit('layout',q*q*area,src,c,upload(p['coords'][2]),I(q),I(1))
    def execute():
        for kernel,grid,block,args in calls:
            kernel(grid,block,args)
    return execute,amount,arena
