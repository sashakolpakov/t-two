from pathlib import Path
import sys
import json
from statistics import median
from random import Random
import tiles,overlap
sys.path[:0]=[str(tiles.HERE.parent/'leaf_tune'),str(tiles.HERE.parent)]
from paired import LeafLibrary
import timing
from timing import cp

def screen(out):
    raw,plan,kernels,counts=tiles.read()
    meta=timing.guard(24)
    pool,arrays,front,old,finish=tiles.setup(cp,raw,plan)
    a,b,c,p,x,y,z=arrays
    rng=cp.random.RandomState(10240)
    for d in (a,b):
        d[:]=rng.standard_normal(d.shape,dtype='f')
    tiles.sequence(front+old[0]+old[1])()
    lib=LeafLibrary()
    ref=p[:487*tiles.Q]
    cases={}
    for m,t in [(1,False),(1,True),(2,True),(2,False),(4,True)]:
        for chunk in (42,84,126,140,168,210,336,504):
            cases[f'{m}-{int(t)}-{chunk}']=overlap.plan(cp,lib,arrays,chunk,counts,old[2],m,t)
    cp.matmul(x,y,out=z)
    tiles.sequence(old[2])()
    original=ref.copy()
    for name,fn in cases.items():
        ref.fill(cp.nan)
        z.fill(cp.nan)
        fn()
        assert bool(cp.array_equal(original.view('u4'),ref.view('u4'))), name
    samples={k:[] for k in cases}
    order=list(cases)
    gen=Random(100)
    for i in range(4):
        gen.shuffle(order)
        for k in order:
            samples[k].append(tiles.measure(cp,cases[k]))
        print(i,sorted((round(median(v),3),k) for k,v in samples.items())[:5],flush=True)
    lib.close()
    meta.update(ms=samples,seed=10240,exact=True)
    with open(out,'x') as f:
        json.dump(meta,f,indent=2)
if __name__=='__main__':
    screen(sys.argv[1])
