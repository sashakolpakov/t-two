"""Apply the same input balancing to the two original fast methods."""
from timing import HERE, cp, np, guard, measure, digest
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path.cwd()))
from cuda_trials import build


def run(args):
    paths=['d2.cu','hs2.cu','plan.json','cuda_trials.py',HERE/'protect.cu',HERE/'control.cu',__file__]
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
    module=cp.RawModule(code=(HERE/'protect.cu').read_text()+(HERE/'control.cu').read_text(),
                        options=('--fmad=false',))
    moments=module.get_function('moments')
    balance=module.get_function('balance')
    apply=module.get_function('equilibrate')
    partial=cp.empty((4,8192),'f8')
    sums=cp.empty(4,'f8')
    d=cp.empty(2,'f4')
    def scaled(gemm):
        def call():
            moments((8192,4),(256,),(a,b,np.int32(n),partial))
            cp.sum(partial,axis=1,out=sums)
            balance((1,),(2,),(sums,d))
            apply((n*n//256,),(256,),(a,b,alt['a'],alt['b'],d,np.int32(n)))
            gemm()
        return call
    for label,fn in other.items():
        methods['scaled_'+label]=scaled(fn)
    measure(methods,a,b,out,args.seed,args.kind,args.rounds,meta,args.output)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('seed',type=int)
    p.add_argument('output',type=Path)
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--kind',default='normal')
    run(p.parse_args())
