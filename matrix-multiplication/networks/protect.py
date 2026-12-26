"""Test sign randomization and block norm balancing, including the estimation passes."""
from timing import HERE, cp, np, guard, measure, digest
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path.cwd()))
from cuda_trials import build


def run(args):
    paths=['d2.cu','hs2.cu','plan.json','cuda_trials.py',HERE/'protect.cu',HERE/'fused.cu',__file__]
    plan=json.loads(Path('plan.json').read_text())
    n=int((plan['buffers']['a']//4)**.5)
    if n not in (10240,20480):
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
    module=cp.RawModule(code=(HERE/'protect.cu').read_text()+(HERE/'fused.cu').read_text(),
                        options=('--fmad=false',))
    k=np.int32(n//20)
    moments=module.get_function('moments')
    balance=module.get_function('balance')
    phases=[module.get_function(f'run{i}') for i in range(3)]
    partial=cp.empty((4,8192),'f8')
    sums=cp.empty(4,'f8')
    d=cp.empty(2,'f4')
    rng=np.random.default_rng(args.seed+537)
    signs=cp.asarray(rng.choice([-1,1],3*n).astype('f4'))
    ctrl=cp.ones_like(signs)
    def adjusted(mask):
        def go():
            moments((8192,4),(256,),(a,b,np.int32(n),partial))
            cp.sum(partial,axis=1,out=sums)
            balance((1,),(2,),(sums,d))
            phases[0](dims,(160,),(a,alt['a'],k,mask,d))
            phases[1](dims,(160,),(b,alt['b'],k,mask,d))
            d2()
            phases[2](dims,(160,),(out,out,k,mask,d))
        return go
    forward,back=[module.get_function(fn) for fn in ['forward','back']]
    dims=(int(k)**2//8,)
    def fused():
        for key in ['a','b']:
            forward(dims,(160,),(pool[key],alt[key],k))
        d2()
        # Each CTA owns the full set of outputs it reads. A barrier
        # separates global loads from stores, so this is safe in place.
        back(dims,(160,),(out,out,k))
    methods.update(fused=fused,balanced=adjusted(ctrl),signed=adjusted(signs))
    meta["sign_seed"]=args.seed+537
    measure(methods,a,b,out,args.seed,args.kind,args.rounds,meta,args.output)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('seed',type=int)
    p.add_argument('output',type=Path)
    p.add_argument('--rounds',type=int,default=6)
    p.add_argument('--kind',default='normal')
    run(p.parse_args())
