"""Instrument the exact two fused programs separately from the primary timing."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import inspect
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

import shared_pair as pair
from shared_pair import ag, run, signed_fused, sparse_control, sparse_join

HERE=Path(__file__).resolve().parent
METHODS=('weighted','signed')


def pins():
    return pair.pins()|{'stages.py':ag.schedule.digest(Path(__file__).read_bytes())}


def stages(method, fn):
    """Tag the unmodified launch list. A slab ends with the first output projection."""
    calls=inspect.getclosurevars(fn).nonlocals['calls']
    names=[kernel.name for kernel,*_ in calls]
    if method=='signed':
        kinds={'pack':'inputs','recover':'outer','cycle':'last','fused':'last'}
        keys=[kinds[n.split('_')[0]] for n in names]
    else:
        lo=names.index('fused')
        hi=len(names)-names[::-1].index('fused')+1
        assert names[lo:hi]==['fused','apply']*321
        assert set(names[:lo]+names[hi:])=={'layout','apply'}
        keys=['inputs']*lo+['last','project']*321+['outer']*(len(names)-hi)
    groups=[]
    for key,call in zip(keys,calls,strict=True):
        if not groups or groups[-1][0]!=key:
            groups.append((key,[]))
        groups[-1][1].append(call)
    return groups,dict(Counter(keys))


def instrument(cp, groups):
    events=[cp.cuda.Event() for _ in range(len(groups)+1)]
    def measure():
        events[0].record()
        for event,(_,calls) in zip(events[1:],groups,strict=True):
            for kernel,grid,block,params in calls:
                kernel(grid,block,params)
            event.record()
        events[-1].synchronize()
        times=Counter()
        for i,(key,_) in enumerate(groups):
            times[key]+=cp.cuda.get_elapsed_time(events[i],events[i+1])
        return dict(stages_ms=dict(times),total_ms=cp.cuda.get_elapsed_time(events[0],events[-1]))
    return measure


def measure(seed,q,record):
    import numpy as np
    import cupy as cp
    import stream
    assert pair.os.environ['NVIDIA_TF32_OVERRIDE']==pair.os.environ['CUPY_TF32']=='0'
    left,right,dest,groups=ag.schedule.geometry(q,seed)
    a,b,c=[cp.empty((len(x),2048,2048),'f') for x in (left,right,dest)]
    inputs={}
    for buf,key,host in zip((a,b),'ab',ag.schedule.inputs(np,q,2048,seed),strict=True):
        inputs[key]=ag.schedule.digest(host)
        buf.set(host)
        del host
    assert record['inputs']==inputs
    ref,norm=ag.bsr.reference(cp,a,b,c,groups)
    cp.get_default_memory_pool().free_all_blocks()
    control=sparse_control if q==16 else signed_fused
    functions,probes,counts,checks={},{},{},{}
    for method,impl,params in [('signed',control,8),('weighted',sparse_join,stream.plan(16))]:
        f,amount=impl.build(cp,np,a,b,c,groups,params)
        assert amount==record['workspace_bytes'][method]
        functions[method]=f
        blocks,counts[method]=stages(method,f)
        probes[method]=instrument(cp,blocks)
        c.fill(cp.nan)
        checks[method]=run.validate(cp,f,c,ref,norm)
        assert checks[method]==record['errors'][method]
        probes[method]()
    samples=[]
    for order in record['order']:
        samples.append({method:probes[method]() for method in order})
    for method in METHODS:
        c.fill(cp.nan)
        assert run.validate(cp,probes[method],c,ref,norm)==checks[method]
    return dict(seed=seed,inputs=inputs,checks=checks,calls=counts,rounds=samples)


def check(data):
    q=data['q']
    assert q in (1,16) and data['source_sha256']==pins()
    assert data['start']<data['end'] and data['tf32'] is False
    old=json.loads((HERE/f'both-{q}.json').read_bytes())
    pair.verify(old,match=True)
    assert data['device']==old['device']
    for case,prior in zip(data['cases'],old['cases'],strict=True):
        assert case['inputs']==prior['inputs'] and case['seed']==prior['seed']
        assert case['checks']==prior['errors']
        for method,keys in [('weighted',{'inputs','last','project','outer'}),('signed',{'inputs','last','outer'})]:
            assert set(case['calls'][method])==keys
            assert case['calls'][method]==data['cases'][0]['calls'][method]
            for sample,pair_order in zip(case['rounds'],prior['order'],strict=True):
                assert list(sample)==pair_order
                row=sample[method]
                assert set(row['stages_ms'])==keys
                assert all(isfinite(v) and v>0 for v in row['stages_ms'].values())
                assert isclose(sum(row['stages_ms'].values()),row['total_ms'],rel_tol=0.001)
        assert case['calls']['weighted']['project']==case['calls']['weighted']['last']==321
    for method in METHODS:
        rows=[sample[method] for case in data['cases'] for sample in case['rounds']]
        times={key:median(row['stages_ms'][key] for row in rows)
               for key in rows[0]['stages_ms']}
        times['total']=median(row['total_ms'] for row in rows)
        print(q,method,'calls',data['cases'][0]['calls'][method],
              'median ms',{key:round(value,3) for key,value in times.items()})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=int,choices=[1,16])
    p.add_argument('--output',type=Path)
    p.add_argument('--check',type=Path,nargs='+')
    args=p.parse_args()
    if not __debug__ or bool(args.run)!=bool(args.output) or args.check and args.run:
        p.error('Enable assertions. Choose --check or --run and --output.')
    if not args.run:
        for path in args.check or [HERE/f'stages-{q}.json' for q in (1,16)]:
            check(json.loads(path.read_bytes()))
        return
    if args.output.exists():
        p.error('Choose a fresh output file')
    import cupy as cp
    q=args.run
    old=json.loads((HERE/f'both-{q}.json').read_bytes())
    pair.verify(old,match=True)
    now=lambda:datetime.now(timezone.utc).isoformat()
    data=dict(start=now(),source_sha256=pins(),q=q,tf32=False,
              device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
              card=pair.os.environ['CUDA_VISIBLE_DEVICES'],cases=[])
    for row in old['cases']:
        cp.get_default_memory_pool().free_all_blocks()
        data['cases'].append(measure(row['seed'],q,row))
    data['end']=now()
    check(data)
    with args.output.open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
