"""Time complete D2 products with different input dispatch and cuBLASLt leaves."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from random import Random
import sys
import math
import json
import tiles

HERE=Path(__file__).resolve().parent
NET=HERE.parent
sys.path[:0]=[str(NET/'leaf_tune'),str(NET)]
SEEDS=(20261222,20261223)
LABELS=('hs2','d2')
ALGO='20/24/26/0/0'


def orders(seed):
    rng=Random(seed)
    result=[]
    for _ in range(4):
        names=list(LABELS)
        rng.shuffle(names)
        rows=[names,names[::-1]]
        rng.shuffle(rows)
        result.extend(rows)
    return result


def pins(raw):
    sources=(Path(__file__),HERE/'tiles.py', NET/'timing.py', NET/'leaf_tune/screen.py',NET/'leaf_tune/sweep.py')
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in sources} | {
            name:sha256(data).hexdigest() for name,data in raw.items()}


def make(cp,plan,raw,arrays,pool,front,old,finish,kernels,counts,mode,block,chunk,algorithms):
    import numpy as np
    from sweep import descriptors,ptr,ref,call
    a,b,c,p,x,y,z=arrays
    handle=ptr()
    call('Create',ref(handle))
    configs={}
    def gemm(x,y,z,algo):
        if algo=='native':
            return lambda:cp.matmul(x,y,out=z)
        spec=x.shape
        if spec not in configs:
            configs[spec]=descriptors(handle,*spec,0,'NN')
        return configs[spec].bind(algo,x,y,z)
    def cleanup():
        cp.cuda.Stream.null.synchronize()
        for cfg in configs.values():
            cfg.close()
        call('Destroy',handle)
    frozen=cp.RawModule(code=raw['hs2.cu'].decode(),options=('--fmad=false',))
    hs=[]
    for step in plan['methods']['hs2']:
        args=[pool[k] for k in step['buffers']]
        if 'gemm' in step:
            b0,m,k=step['gemm']
            xx,yy,zz=args
            hs.append(gemm(xx[:b0*m*k].reshape(b0,m,k),yy[:b0*k*k].reshape(b0,k,k),
                           zz[:b0*m*k].reshape(b0,m,k),algorithms[0]))
        else:
            args.extend(map(np.uint32,step.get('params',[])))
            fn=frozen.get_function(step['name'])
            hs.append(tiles.task(fn,step['threads']//128,128,tuple(args)))
    prep=[tiles.build(cp,mode,side,arrays,kernels,counts,block) for side in range(2)]
    products=[gemm(x[i:i+chunk],y[i:i+chunk],z[i:i+chunk],algorithms[1]) for i in range(0,tiles.R,chunk)]
    stages={'front':tiles.sequence(front),'prepare':tiles.sequence(prep),'multiply':tiles.sequence(products),
            'recover':tiles.sequence(old[2]),'finish':finish}
    return {'hs2':tiles.sequence(hs),'d2':tiles.sequence(stages.values())},stages,cleanup


def trial(cp,timing,arrays,methods,stages,seed):
    a,b,c=[t.reshape(tiles.N,tiles.N) for t in arrays[:3]]
    hashes=timing.generate(a,b,seed,'normal')
    ref=timing.reference(a,b)
    norm=float(cp.linalg.norm(ref))
    def validate():
        result={}
        for name,run in methods.items():
            c.fill(cp.nan)
            run()
            result[name]=timing.check(c,ref,norm)
            assert 0<=result[name]['relative']<2e-4
        return result
    errors=validate()
    order=orders(seed)
    start,end=cp.cuda.Event(),cp.cuda.Event()
    times={k:{name:[] for name in LABELS} for k in ('gpu_ms','wall_ms')}
    start.record()
    end.record()
    end.synchronize()
    for row in order:
        for name in row:
            t=perf_counter()
            start.record()
            methods[name]()
            end.record()
            end.synchronize()
            times['wall_ms'][name].append(1000*(perf_counter()-t))
            times['gpu_ms'][name].append(cp.cuda.get_elapsed_time(start,end))
    replay=validate()
    assert replay==errors
    # Extra boundaries only in this separate stage breakdown.
    profile=[{label:tiles.measure(cp,fn) for label,fn in stages.items()} for _ in range(5)]
    print(seed, {n:median(t) for n,t in times['gpu_ms'].items()}, errors, flush=True)
    print({k:round(median(t[k] for t in profile),3) for k in stages},flush=True)
    return dict(seed=seed,hashes=hashes,order=order,errors=errors,replay=replay,stages=profile,**times)


def run(args):
    import timing
    from timing import cp
    raw,plan,kernels,counts=tiles.read()
    meta=timing.guard(24)
    pool,arrays,front,old,finish=tiles.setup(cp,raw,plan)
    algorithms=['native','native'] if args.native else [ALGO,ALGO]
    methods,stages,cleanup=make(cp,plan,raw,arrays,pool,front,old,finish,kernels,counts,
                                 args.mode,args.block,args.chunk,algorithms)
    meta.update(n=tiles.N, sources=pins(raw), mode=args.mode, block=args.block, chunk=args.chunk,
                algorithms=algorithms, extra_bytes=sum(buf.nbytes for buf in arrays[-3:]),
                cases=[trial(cp,timing,arrays,methods,stages,s) for s in SEEDS])
    cleanup()
    return meta


def audit(record):
    raw,plan,kernels,counts=tiles.read()
    assert record['sources']==pins(raw) and not record['tf32']
    assert record['n']==tiles.N and record['extra_bytes']==12*tiles.Q*tiles.R
    assert record['algorithms'] in ([ALGO,ALGO],['native','native'])
    baseline=NET/'d2-pairs-10240-a6000.json'
    original=json.loads(baseline.read_bytes())
    for seed,case,prior in zip(SEEDS,record['cases'],original['cases'],strict=True):
        assert seed==case['seed']==prior['seed'] and case['order']==orders(seed)==prior['order']
        assert case['hashes']==prior['hashes']
        assert case['errors']==case['replay']
        for label in LABELS:
            assert 0<=case['errors'][label]['relative']<2e-4
            assert math.isfinite(case['errors'][label]['max_abs'])
            if record['algorithms'][0]=='native':
                assert case['errors'][label]==prior['errors'][label]
        assert len(case['stages'])==5
    for clock in ('gpu_ms','wall_ms'):
        times=[[x for c in record['cases'] for x in c[clock][k]] for k in LABELS]
        assert all(len(t)==16 and all(0<x<math.inf for x in t) for t in times)
        saved=[100*(1-b/a) for a,b in zip(*times)]
        print(clock,'HS2 / D2',list(map(median,times)),median(saved),sum(x>0 for x in saved))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    cmd=parser.add_mutually_exclusive_group(required=True)
    cmd.add_argument('--output',type=Path)
    cmd.add_argument('--check',type=Path)
    parser.add_argument('--mode',choices=['pack','cache'],default='pack')
    parser.add_argument('--block',choices=(32,64,128,256),type=int,default=64)
    parser.add_argument('--chunk',type=int,default=3990)
    parser.add_argument('--native',action='store_true')
    args=parser.parse_args()
    if not __debug__ or args.chunk<=0 or (args.output and args.output.exists()):
        parser.error('enable assertions, pick a new file and a positive chunk size')
    if args.output:
        data=run(args)
        with args.output.open('x') as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write('\n')
    else:
        data=json.loads(args.check.read_bytes())
    audit(data)
