"""Audit the published pairs or rerun a paper-selected carrier on CUDA."""
import argparse
import csv
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import dense
import selected
import run
from selected import ag, HERE

JOBS={'single':1,'cycle':16,'dense':None}


def require_choice(data,job,base):
    q=JOBS[job]
    assert data['control']==base and data['candidate']=='weighted'
    assert data['rounds']==4 and data['seeds']==list(ag.schedule.SEEDS)
    if q is None:
        assert data['choice']==selected.dense(10240)
        dense.verify(data)
    else:
        choice,best=selected.shared(q,2048)
        assert data['q']==q and data['counts']['signed']['ops']==best
        assert choice==dict(n=data['counts']['n'],split=0,core=data['counts']['width'],
                            t=data['t'],m=data['counts']['m'],leaf=data['leaf'],
                            ops=data['counts']['weighted']['ops'])
        ag.verify(data)
    return data['summary']


def check_inputs(data):
    import numpy as np
    for row in data['cases']:
        arrays=ag.schedule.inputs(np,data['q'],data['counts']['width'],row['seed'])
        assert row['inputs']==dict(zip('ab',map(ag.schedule.digest,arrays),strict=True))


def timings(job,folder,inputs=False):
    q=JOBS[job]
    for control in (('signed',) if q is None else ('direct','signed')):
        f=folder/('selected-10240.json' if q is None else f'main-{q}-{control}.json')
        data=json.loads(f.read_bytes())
        summary=require_choice(data,job,control)
        if inputs:
            check_inputs(data)
        yield summary if q is None else dict(source=f.name,**summary)


def audit(inputs):
    selected.check()
    for jobs,name in [(('single','cycle'),'summary.csv'),(('dense',),'selected-10240.csv')]:
        table=[row for job in jobs for row in timings(job,HERE,inputs)]
        buf=io.StringIO()
        out=csv.DictWriter(buf,fieldnames=list(table[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(table)
        assert (HERE/name).read_bytes()==buf.getvalue().encode()
        for row in table:
            frac=row['candidate_ops']/row['control_ops']
            rate=frac/(1-row['gpu_saved_pct']/100)
            print(f"{row['n']:6} vs {row['control']:6}  break-even {frac:.3%}  observed {rate:.3%}")
    # A negative fixture. It clears 24.73% but does not use the selected grid.
    other=HERE/'excluded'
    data=json.loads((other/'prefix-10240.json').read_bytes())
    assert data['source']['prefix.py']==sha256((other/'prefix.py.txt').read_bytes()).hexdigest()
    price=data['ops']['weighted']
    assert price==527805777500 and price!=selected.dense(10240)['ops']
    assert price*10000 < data['ops']['signed']*7527
    assert all(k not in data for k in ('choice','counts'))
    print('Excluded alternate prefix confirmed. All published weighted timing rows verified.')


def rerun(job,card,folder):
    os.environ['CUDA_VISIBLE_DEVICES']=str(card)
    q=JOBS[job]
    folder.mkdir(exist_ok=False)
    if q is None:
        dense.measure(folder/'selected-10240.json')
    else:
        choice,_=selected.shared(q,2048)
        assert choice['split']==0 and choice['m']==3
        for control in ('signed','direct'):
            args=SimpleNamespace(q=q,t=choice['t'],leaf=choice['leaf'],control=control,
                rounds=4,seeds=list(ag.schedule.SEEDS),output=folder/f'main-{q}-{control}.json')
            run.main(args)
    for row in timings(job,folder):
        print(row)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',action='store_true',help='recreate the streams on the generating host')
    p.add_argument('--run',choices=JOBS)
    p.add_argument('--card',type=int,default=0)
    p.add_argument('--output',type=Path,help='new output directory for fresh runs')
    args=p.parse_args()
    if not __debug__ or args.card<0 or bool(args.run)!=bool(args.output) or (args.inputs and args.run):
        p.error('Enable assertions. For fresh trials give --run and --output together.')
    if args.run:
        rerun(args.run,args.card,args.output)
    else:
        audit(args.inputs)
