"""Compare fused and two-pass similarity against three ordinary GEMM schedules."""
from timing import HERE, cp, np, guard, measure, digest
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path.cwd()))
from cuda_trials import build


def run(args):
    paths=['d2.cu','hs2.cu','plan.json','cuda_trials.py',HERE/'mean.cu',HERE/'fused.cu',__file__]
    plan=json.loads(Path('plan.json').read_text())
    n=int((plan['buffers']['a']//4)**.5)
    if n not in (10240,20480,30720):
        raise ValueError('unsupported plan')
    meta=guard({10240:9,20480:24,30720:41}[n])
    meta['sources']={Path(p).name:digest(p) for p in paths}
    pool={name:cp.empty(size//4,'f4') for name,size in plan['buffers'].items()}
    a,b,out=[pool[s].reshape(n,n) for s in ('a','b','out')]
    methods={name:build(name,steps,pool) for name,steps in plan['methods'].items()}
    methods['cublas']=lambda:cp.matmul(a,b,out=out)
    alt=dict(pool)
    for key in ['a','b']:
        alt[key]=cp.empty_like(pool[key])
    d2=build('d2',plan['methods']['d2'],alt)
    module=cp.RawModule(code=(HERE/'mean.cu').read_text()+(HERE/'fused.cu').read_text(),
                        options=('--fmad=false',))
    maps=[module.get_function(f'map{i}') for i in range(4)]
    k=np.int32(n//20)
    def step(i,x,y):
        maps[i](((n*n//20+127)//128,),(128,),
                (x,y,k,np.float32(1/16),np.float32(2),np.float32(1/8)))
    def split():
        for key in ['a','b']:
            step(0,pool[key],out)
            step(1,out,alt[key])
        d2()
        step(2,out,alt['a'])
        step(3,alt['a'],out)
    forward,back=[module.get_function(fn) for fn in ['forward','back']]
    dims=(int(k)**2//8,)
    def fused():
        for key in ['a','b']:
            forward(dims,(160,),(pool[key],alt[key],k))
        d2()
        # Each CTA owns the full set of outputs it reads. A barrier
        # separates global loads from stores, so this is safe in place.
        back(dims,(160,),(out,out,k))
    methods.update(split=split,fused=fused)
    measure(methods,a,b,out,args.seed,args.kind,args.rounds,meta,args.output)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('seed',type=int)
    p.add_argument('output',type=Path)
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--kind',default='normal')
    run(p.parse_args())
