"""Isolated 256-side product and recovery test after halving the original order."""
import sys
from pathlib import Path
import json
from statistics import median
from random import Random
import fixed
import pairs
import tiles
import overlap
from paired import LeafLibrary
import timing
from timing import cp
from sweep import descriptors,call,ref,ptr,C

def screen(out):
    raw,plan,kernels,counts=fixed.scale(5120)
    fixed.set_size(5120)
    meta=timing.guard(12)
    pool,arrays,front,old,finish=tiles.setup(cp,raw,plan)
    a,b,c,p,x,y,z=arrays
    rng=cp.random.RandomState(5120)
    for d in (a,b):
        d[:]=rng.standard_normal(d.shape,dtype='f')
    tiles.sequence(front+old[0]+old[1])()
    lib=LeafLibrary()
    def product():
        cp.matmul(x,y,out=z)
    product()
    expected=z.copy()
    cfg=descriptors(lib.handle,*x.shape,0,'NN')
    configs={'native':product}
    for algo in cfg.options:
        op=cfg.bind(algo,x,y,z)
        try:
            op()
        except RuntimeError as error:
            if error.args!=("Matmul",15):
                raise
            continue
        configs[algo]=op
    def race(group,iters):
        samples={k:[] for k in group}
        order=list(group)
        gen=Random(103)
        for i in range(iters):
            gen.shuffle(order)
            for k in order:
                samples[k].append(tiles.measure(cp,group[k]))
        print(sorted((round(median(v),4),k) for k,v in samples.items())[:6],flush=True)
        return samples
    leaves=race(configs,5)
    eligible=[k for k in configs if k!='native']
    best=sorted(eligible,key=lambda k:median(leaves[k]))[:3]
    class Selected:
        def __init__(self,tag):
            self.tag=tag
        def bind(self,*args):
            return lib.bind(*args,algorithm=self.tag)
    alternatives={}
    tiles.sequence(old[2])()
    ref=p[:487*tiles.Q]
    cp.matmul(x,y,out=z)
    tiles.sequence(old[2])()
    original=ref.copy()
    errors={}
    for tag in sorted(set(best+[pairs.ALGO])):
        configs[tag]()
        err=float(cp.max(cp.abs(z-expected)))
        errors[tag]=err
        if err!=0:
            continue
        for chunk in (84,168,252,336,504,840):
            for streams in (1,2):
                key=f'{tag}-{chunk}-{streams}'
                alternatives[key]=overlap.plan(cp,Selected(tag),arrays,chunk,counts,old[2],streams,True)
    for name,fn in alternatives.items():
        ref.fill(cp.nan)
        z.fill(cp.nan)
        fn()
        assert bool(cp.array_equal(original.view('u4'),ref.view('u4'))), name
    samples=race(alternatives,7)
    cfg.close()
    lib.close()
    meta.update(ms=samples,gemm_only=leaves,errors=errors,seed=5120,exact=True)
    with open(out,'x') as f:
        json.dump(meta,f,indent=2)

if __name__=='__main__':
    screen(sys.argv[1])
