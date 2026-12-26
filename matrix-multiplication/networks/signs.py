"""Matched sign control for the Gaussian-plus-one inputs, without scaling."""
from timing import HERE, cp, np, guard, measure, digest
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path.cwd()))
from cuda_trials import build


def run(args):
    paths=['d2.cu','hs2.cu','plan.json','cuda_trials.py',HERE/'protect.cu',HERE/'signs.cu',__file__]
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
    other={name:build(name,steps,alt) for name,steps in plan['methods'].items()}
    module=cp.RawModule(code=(HERE/'protect.cu').read_text()+(HERE/'signs.cu').read_text(),
                        options=('--fmad=false',))
    k=np.int32(n//20)
    phases=[module.get_function(f'run{i}') for i in range(3)]
    apply=module.get_function('sign_both')
    d=cp.ones(2,'f4')
    rng=np.random.default_rng(args.seed+537)
    signs=cp.asarray(rng.choice([-1,1],3*n).astype('f4'))
    r,s,t=signs[:n],signs[n:2*n],signs[2*n:]
    dims=(int(k)**2//8,)
    def signed_change():
        phases[0](dims,(160,),(a,alt['a'],k,signs,d))
        phases[1](dims,(160,),(b,alt['b'],k,signs,d))
        other['d2']()
        phases[2](dims,(160,),(out,out,k,signs,d))
    def signed(fn):
        def go():
            apply((n*n//256,),(256,),(a,alt['a'],r,s,np.int32(n)))
            apply((n*n//256,),(256,),(b,alt['b'],s,t,np.int32(n)))
            fn()
            apply((n*n//256,),(256,),(out,out,r,t,np.int32(n)))
        return go
    methods.update(signed_d2=signed(other['d2']),signed_hs2=signed(other['hs2']),
                   signed_change=signed_change)
    meta["sign_seed"]=args.seed+537
    measure(methods,a,b,out,args.seed,args.kind,args.rounds,meta,args.output)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('seed',type=int)
    p.add_argument('output',type=Path)
    p.add_argument('--rounds',type=int,default=6)
    p.add_argument('--kind',default='normal')
    run(p.parse_args())
