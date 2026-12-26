"""Fuse the final split of the shared signed control as a separate sensitivity."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
from time import perf_counter

import audit_grid as ag
import run
import signed_fused
import sparse_control
import sparse_fused
import sparse_join
import selected


def pins():
    sources=['shared_pair.py','signed_fused.py','sparse_control.py','sparse_join.py','sparse_fused.py']
    return selected.pins()|{k:ag.schedule.digest((ag.HERE/k).read_bytes()) for k in sources}


def verify(data,match=False):
    assert data['source_sha256']==pins() and data['variant']=='shared_final_split'
    assert data['control']=='signed'
    q=data['q']
    choice,best=selected.shared(q,2048)
    assert choice['t']==16 and choice['m']==3 and data['counts']['signed']['ops']==best
    assert data['counts']['weighted']['ops']==choice['ops']
    proxy=dict(data,source_sha256=sparse_fused.pins('signed'))
    row=sparse_fused.verify(proxy)
    if match:
        prior=json.loads((ag.HERE/f'fused-{q}-signed.json').read_bytes())
        sparse_fused.verify(prior,match=True)
        for left,right in zip(data['cases'],prior['cases'],strict=True):
            assert left['order']==right['order'] and left['inputs']==right['inputs']
            assert left['errors']['weighted']==right['errors']['weighted']
            if left['errors']['signed']!=right['errors']['signed']:
                print('Signed rounding changed',q,left['seed'])
    return row


def measure(q,output):
    import numpy as np
    import cupy as cp
    import stream
    choice,best=selected.shared(q,2048)
    assert choice['m']==3 and choice['split']==0
    count=ag.counts(q,choice['t'],choice['leaf'])
    assert count['weighted']['ops']==choice['ops'] and count['signed']['ops']==best
    assert os.environ['NVIDIA_TF32_OVERRIDE']==os.environ['CUPY_TF32']=='0'
    rt=cp.cuda.runtime
    data=dict(q=q,t=16,leaf=4,counts=count,source_sha256=pins(),control='signed',candidate='weighted',
        rounds=4,seeds=list(ag.schedule.SEEDS),variant='shared_final_split',implementation='fused_xy',
        device=rt.getDeviceProperties(0)['name'].decode(),driver=rt.driverGetVersion(),
        runtime=rt.runtimeGetVersion(),card=os.environ['CUDA_VISIBLE_DEVICES'],numpy=np.__version__,
        cupy=cp.__version__,tf32=False,tolerance=ag.TOLERANCE,start=datetime.now(timezone.utc).isoformat(),cases=[])
    before=perf_counter()
    plan=stream.plan(16)
    data.update(maps=plan['maps'],plan_ms=1000*(perf_counter()-before))
    control=signed_fused if q==1 else sparse_control
    for seed in data['seeds']:
        cp.get_default_memory_pool().free_all_blocks()
        left,right,dest,groups=ag.schedule.geometry(q,seed)
        a,b,c=[cp.empty((len(x),2048,2048),'f') for x in (left,right,dest)]
        inputs={}
        for buf,key,host in zip((a,b),'ab',ag.schedule.inputs(np,q,2048,seed),strict=True):
            inputs[key]=ag.schedule.digest(host)
            buf.set(host)
            del host
        ref,norm=ag.bsr.reference(cp,a,b,c,groups)
        cp.get_default_memory_pool().free_all_blocks()
        methods,timing,space={},{},{}
        for name,builder,params in [('signed',control.build,count['depth']),('weighted',sparse_join.build,plan)]:
            before=perf_counter()
            methods[name],space[name]=builder(cp,np,a,b,c,groups,params)
            cp.cuda.Stream.null.synchronize()
            timing[name]=1000*(perf_counter()-before)
        def check(fn):
            return run.validate(cp,fn,c,ref,norm)
        result=run.time_pair(cp,methods,ag.orders(seed,'signed',4),check)
        data['cases'].append(dict(seed=seed,inputs=inputs,norm=norm,entries=c.size,
            build_ms=timing,workspace_bytes=space,**result))
        print(q,seed,result['gpu_ms'],flush=True)
        del methods,a,b,c,ref,buf
    data.update(end=datetime.now(timezone.utc).isoformat(),summary=ag.summarize(data))
    print(verify(data))
    with output.open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--q',type=int,choices=[1,16])
    p.add_argument('--output',type=Path)
    p.add_argument('--check',type=Path)
    args=p.parse_args()
    if not __debug__:
        p.error('Enable assertions')
    if args.check:
        print(verify(json.loads(args.check.read_bytes()),True))
    elif args.q and args.output and not args.output.exists():
        measure(args.q,args.output)
    else:
        p.error('Choose --check FILE or --q Q --output FRESH_FILE')
