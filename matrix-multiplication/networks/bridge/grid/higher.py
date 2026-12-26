"""Matched FP32 sweep with the paper's exact grid and H6-minimizing signed tree."""
import argparse
from datetime import datetime, timezone
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter
import higher_audit as audit
from higher_audit import ag,selected
import plan_bank
import signed
import signed_fused
import run


def pins():
    files=(*audit.EXTRAS,'signed_fused.py','higher_audit.py')
    return selected.pins()|{name:sha256((audit.HERE/name).read_bytes()).hexdigest() for name in files}


class Scratch:
    """Both methods can use the same arena because the paired calls never overlap."""
    def __init__(self,cp,arena):
        self.cp=cp
        self.arena=arena
    def __getattr__(self,key):
        return getattr(self.cp,key)
    def empty(self,n,dtype):
        assert dtype==self.cp.float32
        if n>self.arena.size:
            return self.cp.empty(n,dtype=dtype)
        return self.arena[:n]


def validate(cp,np,fn,c,ref,norm):
    c.fill(cp.nan)
    fn()
    err=peak=0.
    digest=sha256()
    for start in range(0,c.shape[-1],512):
        rows=slice(start,start+512)
        values=c[0,rows].get()
        digest.update(values)
        dif=values-ref[rows]
        peak=max(peak,float(np.max(np.abs(dif))))
        err+=float(np.sum(dif*dif))
    relative=err**0.5/norm
    assert 0<=relative<ag.TOLERANCE and np.isfinite(peak)
    return dict(relative_frobenius=relative,max_absolute=peak,sha256=digest.hexdigest())


def measure(np,cp,p,n,folder,variants):
    import bands
    choice,count,maps=audit.selection(n)
    assert (p['t'],p['m'],p['maps'],p['q']*choice['leaf'])==(choice['t'],choice['m'],maps,n)
    rt=cp.cuda.runtime
    assert os.environ['NVIDIA_TF32_OVERRIDE']==os.environ['CUPY_TF32']=='0'
    base=dict(start=datetime.now(timezone.utc).isoformat(),q=1,t=choice['t'],leaf=choice['leaf'],
              control='signed',candidate='weighted',seeds=list(ag.schedule.SEEDS),rounds=4,
              device=rt.getDeviceProperties(0)['name'].decode(),card=os.environ['CUDA_VISIBLE_DEVICES'],
              driver=rt.driverGetVersion(),runtime=rt.runtimeGetVersion(),cupy=cp.__version__,
              numpy=np.__version__,tf32=False,tolerance=ag.TOLERANCE,choice=choice,counts=count,
              source_sha256=pins(),maps=maps,plan_ms=p['plan_ms'],bank_sha256=p['sha'])
    print('Preparing',choice,variants,flush=True)
    a,b,c=[cp.empty((1,n,n),'f') for _ in range(3)]
    inputs=[]
    for seed in base['seeds']:
        arrays=list(ag.schedule.inputs(np,1,n,seed))
        hashes=dict(zip('ab',map(ag.schedule.digest,arrays)))
        a.set(arrays[0])
        b.set(arrays[1])
        ref,norm=ag.bsr.reference(cp,a,b,c,[[(0,0,0)]])
        inputs.append((seed,arrays,hashes,ref[0].get(),norm))
        del ref
    cp.get_default_memory_pool().free_all_blocks()
    before=perf_counter()
    weighted,amount,arena=bands.build(cp,p,choice['leaf'],a,b,c)
    cp.cuda.Stream.null.synchronize()
    weighted_ms=1000*(perf_counter()-before)
    print('Prepared',n,'workspace',amount,'free',rt.memGetInfo()[0],'ms',weighted_ms,flush=True)
    for variant in variants:
        path=folder/f'{variant}-{n}.json'
        start=perf_counter()
        control=signed if variant=='higher' else signed_fused
        tree,space=control.build(Scratch(cp,arena),np,a,b,c,[[(0,0,0)]],count['depth'])
        cp.cuda.Stream.null.synchronize()
        timing=1000*(perf_counter()-start)
        data=dict(base,variant=variant,cases=[],host_peak_bytes=run.peak_rss())
        for seed,arrays,hashes,ref,norm in inputs:
            a.set(arrays[0])
            b.set(arrays[1])
            def check(fn):
                return validate(cp,np,fn,c,ref,norm)
            results=run.time_pair(cp,dict(signed=tree,weighted=weighted),ag.orders(seed,'signed',4),check)
            data['cases'].append(dict(seed=seed,inputs=hashes,entries=n*n,norm=norm,
                build_ms=dict(signed=timing,weighted=weighted_ms),
                workspace_bytes=dict(signed=space,weighted=amount),**results))
            print(n,variant,seed,results['gpu_ms'],flush=True)
        data.update(end=datetime.now(timezone.utc).isoformat(),summary=ag.summarize(data))
        audit.verify(data,n)
        audit.compare_prior(data,n)
        with path.open('x') as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write('\n')
        print(n,variant,'GPU saved',data['summary']['gpu_saved_pct'],flush=True)


def main(args):
    import numpy as np
    import cupy as cp
    plans={}
    for n in args.orders:
        spec,_,_=audit.selection(n)
        assert all(not (args.output/f'{v}-{n}.json').exists() for v in args.variants)
        t=spec['t']
        if t not in plans:
            path=args.cache/f'bank{t}'
            if not path.exists():
                plan_bank.create(path,t)
            plans[t]=plan_bank.read(path)
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        measure(np,cp,plans[t],n,args.output,args.variants)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('orders',type=int,nargs='+',choices=audit.ORDERS)
    p.add_argument('--variants',nargs='+',choices=['higher','pairedfusion'],default=['higher'])
    p.add_argument('--cache',type=Path,default=Path('.'))
    p.add_argument('--output',type=Path,default=Path('.'))
    args=p.parse_args()
    if not __debug__:
        p.error('Enable assertions')
    main(args)
