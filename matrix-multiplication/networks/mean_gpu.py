"""Run in a CUDA export directory or its scaled copy. No overwrite."""
from timing import HERE, cp, np, guard, measure, digest
from pathlib import Path
import sys
import json
import argparse

sys.path.insert(0,str(Path.cwd()))
from cuda_trials import build


def run(args):
    paths=['d2.cu','hs2.cu','plan.json','cuda_trials.py',HERE/'mean.cu',__file__]
    plan=json.loads(Path('plan.json').read_text())
    n=int((plan['buffers']['a']//4)**.5)
    if n not in (10240,20480):
        raise ValueError('unsupported plan')
    meta=guard(24 if n==20480 else 9)
    meta['sources']={Path(p).name:digest(p) for p in paths}
    pool={name:cp.empty(size//4,'f4') for name,size in plan['buffers'].items()}
    a,b,out=[pool[s].reshape(n,n) for s in ('a','b','out')]
    methods={name:build(name,steps,pool) for name,steps in plan['methods'].items()}
    methods['cublas']=lambda:cp.matmul(a,b,out=out)
    transformed=dict(pool)
    for name in ['a','b']:
        transformed[name]=cp.empty_like(pool[name])
    d2=build('d2',plan['methods']['d2'],transformed)
    module=cp.RawModule(code=(HERE/'mean.cu').read_text(),options=('--fmad=false',))
    maps=[module.get_function(f'map{i}') for i in range(4)]
    def trial(c,d,beta):
        def step(i,x,y):
            maps[i](((n*n//20+127)//128,),(128,),
                    (x,y,np.int32(n//20),np.float32(c),np.float32(d),np.float32(beta)))
        def call():
            for key in ['a','b']:
                step(0,pool[key],out)
                step(1,out,transformed[key])
            d2()
            step(2,out,transformed['a'])
            step(3,transformed['a'],out)
        return call
    meta['gauges']={}
    for name in args.gauges:
        c,d,beta=map(float,name.split(','))
        key=f'H{c:g}x{d:g}s{beta:g}'
        meta['gauges'][key]=[c,d,beta]
        methods[key]=trial(c,d,beta)
    measure(methods,a,b,out,args.seed,args.kind,args.rounds,meta,args.output)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('seed',type=int)
    p.add_argument('output',type=Path)
    p.add_argument('--rounds',type=int,default=8)
    p.add_argument('--kind',default='normal')
    p.add_argument('--gauges',nargs='+',default=['0.0625,2,0','0.0625,2,0.125'])
    run(p.parse_args())
