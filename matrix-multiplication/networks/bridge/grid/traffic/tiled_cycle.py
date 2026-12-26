"""Time cache tiling on the fixed W16 cycle against three controls, or measure whole-call traffic separately."""
import argparse
from contextlib import redirect_stdout
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

HERE=Path(__file__).resolve().parent
GRID=HERE.parent
sys.path[:0]=[str(HERE),str(GRID)]
import project_cycle as original
from project_cycle import (capture, projection, run, sparse_join, sparse_control,
                           ag, selected, expected, CONTROLS)
import locality


def pins():
    files=('tiled_cycle.py','locality.py','input_tiling.py','output_tiling.py')
    return original.pins()|{k:sha256((HERE/k).read_bytes()).hexdigest() for k in files}


def stages(cp,fn,c,expected_hash):
    """Diagnostic boundaries only, never placed inside the paired timers."""
    import inspect
    calls=inspect.getclosurevars(fn).nonlocals
    marks=[cp.cuda.Event() for _ in range(4)]
    def apply(seq):
        for kernel,grid,block,params in seq:
            kernel(grid,block,params)
    times=[]
    for _ in range(2):
        c.fill(cp.nan)
        marks[0].record()
        apply(calls['before'])
        marks[1].record()
        calls['middle']()
        marks[2].record()
        apply(calls['after'])
        marks[3].record()
        marks[3].synchronize()
        times.append([cp.cuda.get_elapsed_time(a,b) for a,b in zip(marks,marks[1:])])
    assert ag.bsr.digest(c)==expected_hash
    return times


def case(cp,np,plan,index,profiler):
    seed=ag.schedule.SEEDS[index]
    left,right,dest,groups=ag.schedule.geometry(16,seed)
    a,b,c=[cp.empty((len(x),2048,2048),'f') for x in (left,right,dest)]
    inputs={}
    for buf,key,host in zip((a,b),'ab',ag.schedule.inputs(np,16,2048,seed),strict=True):
        inputs[key]=ag.schedule.digest(host)
        buf.set(host)
        del host
    original,errors=expected(index)
    assert inputs==original
    if profiler is None:
        ref,norm=ag.bsr.reference(cp,a,b,c,groups)
    cp.get_default_memory_pool().free_all_blocks()
    methods,workspace,build={},{},{}
    for name,fn,args in (('register',sparse_join.build,(np,a,b,c,groups,plan)),
                         ('signed',sparse_control.build,(np,a,b,c,groups,8)),
                         ('direct',run.direct,(a,b,c,groups))):
        tic=perf_counter()
        methods[name],workspace[name]=fn(cp,*args)
        cp.cuda.Stream.null.synchronize()
        build[name]=1e3*(perf_counter()-tic)
    tic=perf_counter()
    methods['previous'],prior=projection.bind(cp,np,plan,methods['register'])
    cp.cuda.Stream.null.synchronize()
    build['previous']=1e3*(perf_counter()-tic)
    tic=perf_counter()
    methods['weighted'],info=locality.bind(cp,np,plan,methods['register'],methods['previous'])
    cp.cuda.Stream.null.synchronize()
    build['weighted']=1e3*(perf_counter()-tic)
    result=dict(seed=seed,inputs=inputs,entries=c.size,plan=info,projection=prior,build_ms=build,
                shared_workspace_bytes=workspace)
    if profiler is not None:
        obs={}
        labels=['previous','weighted','signed']
        for key in (labels if not index else labels[::-1]):
            d=capture.test_call(cp,profiler,methods[key],c,errors[key]['sha256'],2)
            obs[key]=d
            print('profile',seed,key,d['samples'],flush=True)
        return dict(result,observations=obs)
    def check(fn):
        return run.validate(cp,fn,c,ref,norm)
    pairs={}
    for name in (CONTROLS if not index else CONTROLS[::-1]):
        p=run.time_pair(cp,{k:methods[k] for k in (name,'weighted')},
                        ag.orders(seed,name,4),check)
        assert p['errors']['weighted']['sha256']==errors['weighted']['sha256']
        if name=='previous':
            assert p['errors']['previous']==p['errors']['weighted']
        pairs[name]=p
        print('events',seed,name,{k:median(v) for k,v in p['gpu_ms'].items()},flush=True)
    diagnostics={k:stages(cp,methods[k],c,errors[k]['sha256']) for k in ('previous','weighted')}
    return dict(result,norm=norm,pairs=pairs,stages_ms=diagnostics)


def measure(profile):
    import cupy as cp, numpy as np, stream
    assert os.environ['NVIDIA_TF32_OVERRIDE']==os.environ['CUPY_TF32']=='0'
    choice,best=selected.shared(16,2048)
    count=ag.counts(16,16,4)
    assert (choice['t'],choice['m'],choice['leaf'],choice['split'])==(16,3,4,0)
    assert count['weighted']['ops']==choice['ops'] and count['signed']['ops']==best
    rt=cp.cuda.runtime
    data=dict(start=capture.now(),source_sha256=pins(),choice=choice,counts=count,
              device=rt.getDeviceProperties(0)['name'].decode(),driver=rt.driverGetVersion(),
              runtime=rt.runtimeGetVersion(),card=os.environ['CUDA_VISIBLE_DEVICES'],
              cupy=cp.__version__,numpy=np.__version__,tf32=False,profile=profile,cases=[])
    tic=perf_counter()
    plan=stream.plan(16)
    data['plan_ms']=1e3*(perf_counter()-tic)
    assert plan['maps']==[count[k] for k in ('alpha','beta','gamma')]
    print('Host plan ms',data['plan_ms'],flush=True)
    p=capture.counters.Counters(cp) if profile else None
    try:
        if p:
            data.update(cupti=p.version,metrics=capture.counters.METRICS,sanity=p.stream())
        for i in range(len(ag.schedule.SEEDS)):
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            data['cases'].append(case(cp,np,plan,i,p))
    finally:
        if p:
            p.close()
    return dict(data,end=capture.now())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',action='store_true')
    parser.add_argument('--output',type=Path,help='new JSON file, default stdout')
    args=parser.parse_args()
    if not __debug__ or (args.output and args.output.exists()):
        parser.error('Enable assertions and use a fresh destination')
    with redirect_stdout(sys.stderr):
        receipt=measure(args.profile)
    text=json.dumps(receipt,indent=2,allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x') as f:
            f.write(text)
    else:
        sys.stdout.write(text)
