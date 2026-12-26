"""CUPTI user ranges around intact products, with independent event times.

Run with NumPy, CuPy and permission to collect GPU hardware counters.
Standard output is one JSON record per experiment. Progress goes to stderr.
"""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
GRID=HERE.parent
sys.path[:0]=[str(HERE),str(GRID)]
import counters
import higher
import shared_pair
from higher import ag, signed, signed_fused, run, plan_bank
from shared_pair import sparse_control, sparse_join


def pins():
    extra={name:sha256((HERE/name).read_bytes()).hexdigest() for name in
           ('capture.py','counters.py','ranges.cpp')}
    return higher.pins()|shared_pair.pins()|extra


def sources(case):
    if case in ('single','cycle'):
        q=1 if case=='single' else 16
        return {
            'weighted':(f'main-{q}-signed.json','weighted'),
            'signed':(f'main-{q}-signed.json','signed'),
            'weighted_fused':(f'both-{q}.json','weighted'),
            'signed_fused':(f'both-{q}.json','signed'),
            'direct':(f'fused-{q}-direct.json','direct')}
    assert int(case) in higher.audit.ORDERS
    return {'bands':(f'higher-{case}.json','weighted'),
            'signed':(f'higher-{case}.json','signed'),
            'signed_fused':(f'pairedfusion-{case}.json','signed')}


def now():
    return datetime.now(timezone.utc).isoformat()


def timed(cp,fn):
    start,end=cp.cuda.Event(),cp.cuda.Event()
    start.record()
    fn()
    end.record()
    end.synchronize()
    return float(cp.cuda.get_elapsed_time(start,end))


def test_call(cp,profiler,fn,c,ref,repeat):
    # Warmup, then one ordinary timed call. The counter replay has no timer.
    # Compare full outputs of both paths with the archived FP64-checked result.
    c.fill(cp.nan)
    fn()
    cp.cuda.Stream.null.synchronize()
    c.fill(cp.nan)
    elapsed=timed(cp,fn)
    result=ag.bsr.digest(c)
    assert result==ref, (result,ref)
    samples=[]
    for _ in range(repeat):
        c.fill(cp.nan)
        metrics=profiler.sample(fn)
        digest=ag.bsr.digest(c)
        assert result==digest
        samples.append(dict(sha256=digest,**metrics))
    return dict(sha256=result,gpu_ms=elapsed,samples=samples)


def block_call(method,cp,np,arrays,groups,plan):
    a,b,c=arrays
    q=len(a)
    if method=='direct':
        return run.direct(cp,a,b,c,groups)
    if method.startswith('weighted'):
        import stream
        return (stream if method=='weighted' else sparse_join).build(cp,np,a,b,c,groups,plan)
    impl=signed if method=='signed' else (signed_fused if q==1 else sparse_control)
    return impl.build(cp,np,a,b,c,groups,8)


def measure(cp,np,profiler,case,cache):
    start=now()
    labels=sources(case)
    records={name:json.loads((GRID/file).read_bytes()) for name,(file,_) in labels.items()}
    control=next(iter(records.values()))
    q=control['q']
    n=control['counts']['width']
    blocked=case in ('single','cycle')
    if blocked:
        import stream
        plan=stream.plan(16)
        assert plan['maps']==[control['counts'][k] for k in ('alpha','beta','gamma')]
    else:
        import bands
        choice,prices,maps=higher.audit.selection(n)
        assert choice==control['choice'] and prices==control['counts']
        t=choice['t']
        if t not in cache:
            cache[t]=plan_bank.read(args.cache/f'bank{t}')
        plan=cache[t]
        assert plan['sha']==control['bank_sha256'] and plan['maps']==maps
    left,right,dest,_=ag.schedule.geometry(q,ag.schedule.SEEDS[0])
    arrays=[cp.empty((len(slot),n,n),'f') for slot in (left,right,dest)]
    a,b,c=arrays
    if not blocked:
        grid,space,arena=bands.build(cp,plan,choice['leaf'],a,b,c)
        scratch=higher.Scratch(cp,arena)
        methods={'bands':(grid,space)}
        for name,impl in [('signed',signed),('signed_fused',signed_fused)]:
            methods[name]=impl.build(scratch,np,a,b,c,[[(0,0,0)]],prices['depth'])
    trials=[]
    for index,seed in enumerate(ag.schedule.SEEDS):
        groups=ag.schedule.geometry(q,seed)[3]
        inputs={}
        for buf,key,host in zip((a,b),'ab',ag.schedule.inputs(np,q,n,seed),strict=True):
            inputs[key]=ag.schedule.digest(host)
            buf.set(host)
            del host
        observations={}
        for method in (list(labels) if not index else list(reversed(labels))):
            prior=records[method]['cases'][index]
            key=labels[method][1]
            assert prior['seed']==seed and prior['inputs']==inputs
            if blocked:
                gc.collect()
                cp.get_default_memory_pool().free_all_blocks()
                fn,size=block_call(method,cp,np,arrays,groups,plan)
            else:
                fn,size=methods[method]
            assert size==prior['workspace_bytes'][key],(size,prior['workspace_bytes'][key])
            data=test_call(cp,profiler,fn,c,prior['errors'][key]['sha256'],2 if blocked else 1)
            print(case,seed,method,round(data['gpu_ms'],3),[x[counters.METRICS[0]]+x[counters.METRICS[1]]
                  for x in data['samples']],file=sys.stderr,flush=True)
            observations[method]=dict(workspace=int(size),**data)
            del fn
        trials.append(dict(seed=seed,inputs=inputs,observations=observations))
    return dict(case=case,start=start,end=now(),trials=trials,
                records={file:sha256((GRID/file).read_bytes()).hexdigest() for file,_ in labels.values()})


def main(args):
    import numpy as np
    import cupy as cp
    assert os.environ['NVIDIA_TF32_OVERRIDE']==os.environ['CUPY_TF32']=='0'
    rt=cp.cuda.runtime
    profiler=counters.Counters(cp)
    header=dict(source_sha256=pins(),device=rt.getDeviceProperties(0)['name'].decode(),
                card=os.environ['CUDA_VISIBLE_DEVICES'],driver=rt.driverGetVersion(),
                runtime=rt.runtimeGetVersion(),cupti=profiler.version,cupy=cp.__version__,
                numpy=np.__version__,tf32=False,metrics=counters.METRICS)
    cache={}
    for case in args.cases:
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        with redirect_stdout(sys.stderr):
            if case=='sanity':
                result=dict(case=case,checks=[profiler.stream(p) for p in (23,26,27)])
            else:
                result=measure(cp,np,profiler,case,cache)
        print(json.dumps(dict(**header,**result),allow_nan=False),flush=True)
    profiler.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cases',nargs='+',choices=['sanity','single','cycle',*map(str,higher.audit.ORDERS)])
    p.add_argument('--cache',type=Path,default=GRID)
    args=p.parse_args()
    if not __debug__ or len(args.cases)!=len(set(args.cases)):
        p.error('Enable assertions and name each case only once')
    main(args)
