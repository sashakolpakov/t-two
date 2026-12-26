"""Bound the live work and stream operand batches to the cuBLASLt workers."""
from itertools import accumulate
from pathlib import Path
from random import Random
import sys
import json
from statistics import median
import tiles,overlap,pairs


def input_source(kernels,counts,side):
    code=tiles.packed(kernels,counts,side,False)
    code=code.replace('float* __restrict__ dst) {','float* __restrict__ dst, uint first, uint count) {')
    code=code.replace('uint b=blockIdx.x%29;', 'uint b=first+blockIdx.x%count;')
    code=code.replace('blockIdx.x/29','blockIdx.x/count')
    return code


def frontends(cp,kernels,counts):
    return [tiles.module(cp,input_source(kernels,counts,s),f'pack{s}') for s in range(2)]


def prepare(cp,functions,arrays,i,j,block):
    from numpy import uint32
    a,b,c,p,x,y,z=arrays
    return [tiles.task(f,tiles.Q*(j-i)//block,block,(src,c,dst,uint32(i),uint32(j-i)))
            for f,src,dst in zip(functions,(a,b),(x,y))]


def schedule(cp,lib,arrays,counts,old,front,finish,functions,width,block,chunk,concurrency,advance=1):
    from cupy.cuda import Stream,Event
    main=Stream.null
    workers=[Stream(non_blocking=True) for _ in range(concurrency)]
    pack=Stream(non_blocking=True)
    recover=Stream(non_blocking=True)
    event=lambda:Event(disable_timing=True)
    offsets=list(accumulate(counts,initial=0))
    stops=list(range(width,29,width))+[29]
    boundaries=[0]+stops
    packs=[prepare(cp,functions,arrays,i,j,block) for i,j in zip(boundaries,stops)]
    packed=[event() for _ in packs]
    first=event()
    done=event()
    groups=overlap.leaves(cp,lib,arrays,chunk,workers)
    completed=[event() for _ in groups]
    def publish(k):
        with pack:
            for prep in packs[k]:
                prep()
            packed[k].record(pack)
    def run():
        for fn in front:
            fn()
        first.record(main)
        pack.wait_event(first)
        publish(0)
        batch=0
        adj=0
        for i,((fn,worker,stop),ev) in enumerate(zip(groups,completed)):
            while stop>offsets[stops[batch]]:
                batch+=1
                publish(batch)
            worker.wait_event(packed[batch])
            fn()
            ev.record(worker)
            # Launch work on the next window before the product stream drains.
            if advance and batch+1<len(stops) and stop+advance*chunk>offsets[stops[batch]]:
                batch+=1
                publish(batch)
            recover.wait_event(ev)
            with recover:
                while adj<len(counts) and offsets[adj+1]<=stop:
                    old[2][adj]()
                    adj+=1
        done.record(recover)
        main.wait_event(done)
        finish()
    return run


def screen(out):
    from paired import LeafLibrary
    import timing
    from timing import cp
    raw,plan,kernels,counts=tiles.read()
    meta=timing.guard(24)
    pool,arrays,front,old,finish=tiles.setup(cp,raw,plan)
    a,b,c,p,x,y,z=arrays
    rng=cp.random.RandomState(10240)
    for d in (a,b):
        d[:]=rng.standard_normal(d.shape,dtype='f')
    lib=LeafLibrary()
    fn=frontends(cp,kernels,counts)
    cases={}
    for width in (5,10,15,20,29):
        for b,chunk,st in [(64,84,2),(64,168,1),(128,84,2),(64,42,2)]:
            key=f'{width}/{b}/{chunk}/{st}'
            cases[key]=schedule(cp,lib,arrays,counts,old,front,finish,fn,width,b,chunk,st,0)
    tiles.sequence(front+old[0]+old[1])()
    cp.matmul(x,y,out=z)
    tiles.sequence(old[2])()
    finish()
    original=c.copy()
    for name,run in cases.items():
        c.fill(cp.nan)
        x.fill(cp.nan)
        y.fill(cp.nan)
        z.fill(cp.nan)
        run()
        assert bool(cp.array_equal(original.view('u4'),c.view('u4'))), name
    samples={k:[] for k in cases}
    order=list(cases)
    gen=Random(100)
    for i in range(5):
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
