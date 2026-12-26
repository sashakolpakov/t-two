"""Offline audit, nonnegative relative-error fits and grouped prediction tests."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from itertools import combinations
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, median
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import capture
import block_counts as counts
import dense_counts

GRID=HERE.parent
CASES=('single','cycle',*map(str,dense_counts.ORDERS))
FILES={'block':('sanity','single','cycle'),'small':('sanity','2048'),
       'large0':('20480','10240','8192'),'large1':('16384','14336','12288')}
FEATURE={'C':'ops','V':'logical_bytes','D':'dram_bytes','L':'l2_bytes'}
MODELS=('C','V','CV','D','CD','CL','CDL')
PRIMARY='CD'
READ,WRITE,L2=capture.counters.METRICS


def archive(replay=None):
    records={}
    checks=[]
    for name,cases in (FILES.items() if replay is None else [(None,None)]):
        path=HERE/(name+'.jsonl') if replay is None else replay
        items=list(map(json.loads,path.read_text().splitlines()))
        if cases:
            assert tuple(i['case'] for i in items)==cases
        else:
            assert len(items)>1 and items[0]['case']=='sanity'
            assert len(set(i['case'] for i in items))==len(items)
        for data in items:
            assert data['device']=='NVIDIA RTX A6000' and data['tf32'] is False
            assert data['source_sha256']==capture.pins() and data['cupti']==28
            if name:
                assert data['card']==('1' if name in ('block','large1') else '0')
            assert data['metrics']==[READ,WRITE,L2]
            if data['case']=='sanity':
                for row,power in zip(data['checks'],(23,26,27),strict=True):
                    volume=row['per_direction']
                    assert volume==4*2**power and len(row['samples'])==3
                    for s in row['samples']:
                        assert all(isfinite(s[k]) and s[k]>0 for k in ('gpu_ms',READ,WRITE,L2))
                        assert abs(s[L2]/(2*volume)-1)<0.02
                        checks.append(dict(card=data['card'],bytes_each_way=volume,
                            read_bytes=s[READ],write_bytes=s[WRITE],l2_bytes=s[L2],gpu_ms=s['gpu_ms']))
            else:
                assert data['start']<data['end']
                records[data['case']]=data
    assert set(records)<=set(CASES) and (replay or set(records)==set(CASES))
    return records,checks


def observe(case,data):
    """Join counters to validated outputs and the original unprofiled clocks."""
    labels=capture.sources(case)
    assert set(data['records'])=={file for file,_ in labels.values()}
    seeds=capture.ag.schedule.SEEDS
    for row,seed in zip(data['trials'],seeds,strict=True):
        assert row['seed']==seed
        assert list(row['observations'])==(list(labels) if seed==seeds[0] else list(reversed(labels)))
    for method,(file,key) in labels.items():
        raw=(GRID/file).read_bytes()
        assert data['records'][file]==sha256(raw).hexdigest()
        prior=json.loads(raw)
        assert prior['device']==data['device'] and prior['tf32'] is False
        assert prior['summary']==capture.ag.summarize(prior)
        q=prior['q']
        n=prior['counts']['n']
        if case in ('single','cycle'):
            assert q==(1 if case=='single' else 16)
            if key=='direct':
                bill=dict(ops=prior['counts'][key]['ops'],bytes=None)
            else:
                bill=counts.counts(q,method)
        else:
            assert n==int(case) and q==1
            dense_counts.check_bank(n,prior['bank_sha256'])
            bill=dense_counts.counts(n,method)
        assert bill['ops']==prior['counts'][key]['ops']
        samples=[]
        event_times=[]
        old_times=[]
        for row,prev in zip(data['trials'],prior['cases'],strict=True):
            assert row['seed']==prev['seed'] and row['inputs']==prev['inputs']
            obs=row['observations'][method]
            assert obs['workspace']==prev['workspace_bytes'][key]
            assert obs['sha256']==prev['errors'][key]['sha256']==prev['replay'][key]['sha256']
            assert len(obs['samples'])==(2 if case in ('single','cycle') else 1)
            assert isfinite(obs['gpu_ms']) and obs['gpu_ms']>0
            event_times.append(obs['gpu_ms'])
            old_times.extend(prev['gpu_ms'][key])
            for s in obs['samples']:
                assert s['sha256']==obs['sha256']
                assert all(type(s[k]) is int and s[k]>0 for k in (READ,WRITE,L2))
                samples.append(s)
        assert len(old_times)==8 and len(event_times)==2
        # Preserve exact additivity of reported components. Fit to their sum.
        read,write,l2=(median(s[k] for s in samples) for k in (READ,WRITE,L2))
        totals=[s[READ]+s[WRITE] for s in samples]
        yield dict(case=case,n=n,q=q,method=method,ops=bill['ops'],logical_bytes=bill['bytes'],
                   read_bytes=read,write_bytes=write,dram_bytes=read+write,l2_bytes=l2,
                   gpu_ms=median(old_times),fresh_ms=median(event_times),fit_ms=None,held_ms=None,
                   counter_passes=len(samples),dram_min=min(totals),dram_max=max(totals),
                   timing_source=file,card=int(data['card']))


def eligible(row):
    # Same signed programs at n=2048 already appear alongside the block trials.
    return row['method']!='direct' and not (row['case']=='2048' and row['method']!='bands')


def solve(a,b):
    """Tiny partial-pivoted linear solve on a normalized active set."""
    ab=[r+[v] for r,v in zip(a,b,strict=True)]
    for i in range(len(ab)):
        j=max(range(i,len(ab)),key=lambda k:abs(ab[k][i]))
        ab[i],ab[j]=ab[j],ab[i]
        if abs(ab[i][i])<1e-12:
            return None
        ab[i]=[x/ab[i][i] for x in ab[i]]
        for k in range(len(ab)):
            if k!=i:
                ab[k]=[x-ab[k][i]*y for x,y in zip(ab[k],ab[i],strict=True)]
    return [r[-1] for r in ab]


def predict(fit,row):
    return sum(rate*(row[FEATURE[key]]/1e9) for key,rate in fit.items())


def fit(rows,model):
    """Minimize the sum of squared fractional errors. Units are ps/operation or ps/byte."""
    assert rows and all(eligible(r) for r in rows)
    columns={k:[r[FEATURE[k]]/1e9/r['gpu_ms'] for r in rows] for k in model}
    dot=lambda x,y: sum(u*v for u,v in zip(x,y,strict=True))
    norms={k:sqrt(dot(x,x)) for k,x in columns.items()}
    x={k:[v/norms[k] for v in col] for k,col in columns.items()}
    best,error=None,float('inf')
    # With <=3 variables, enumerate all faces of the nonnegative orthant.
    for size in range(1,len(model)+1):
        for active in combinations(model,size):
            v=solve([[dot(x[i],x[j]) for j in active] for i in active],[sum(x[i]) for i in active])
            if v is None or min(v)<0:
                continue
            p={k:0. for k in model}
            p.update({k:u/norms[k] for k,u in zip(active,v,strict=True)})
            sse=sum((predict(p,r)/r['gpu_ms']-1)**2 for r in rows)
            if sse<error:
                best,error=p,sse
    assert best is not None and all(isfinite(v) and v>=0 for v in best.values())
    return best


def pairs():
    """Same paired controls and candidate clocks as in the paper."""
    for q,case in [(1,'single'),(16,'cycle')]:
        yield case,'weighted','signed',f'main-{q}-signed.json'
        yield case,'weighted_fused','signed',f'fused-{q}-signed.json'
        yield case,'weighted_fused','signed_fused',f'both-{q}.json'
    for n in dense_counts.ORDERS:
        yield str(n),'bands','signed',f'higher-{n}.json'
        yield str(n),'bands','signed_fused',f'pairedfusion-{n}.json'


def conversion(train,method):
    """Relative least squares for D = k*V in a known kernel family."""
    ratios=[r['logical_bytes']/r['dram_bytes'] for r in train if method in ('all',r['method'])]
    assert ratios
    return sum(ratios)/sum(z*z for z in ratios)


def projected(coeff,k,row):
    # This path has no access to the target program's measured traffic.
    return (coeff['C']*row['ops']+coeff['D']*k*row['logical_bytes'])/1e9


def deployment(rows):
    """Fit traffic on the remaining orders, then score a new order using C,V only."""
    base=[r for r in rows if eligible(r)]
    groups=['all',*sorted({r['method'] for r in base})]
    profile=[]
    for group in groups:
        members=[r for r in base if group in ('all',r['method'])]
        ratios=[r['dram_bytes']/r['logical_bytes'] for r in members]
        profile.append(dict(method=group,observations=len(members),k=conversion(base,group),
                            low=min(ratios),high=max(ratios)))
    estimates=[]
    predictions=[]
    tests=[]
    for mode in ('all','family'):
        results={}
        time_errors=[]
        volume_errors=[]
        for order in sorted({r['n'] for r in base}):
            subset=[r for r in base if r['n']!=order]
            coeff=fit(subset,PRIMARY)
            for row in rows:
                if row['n']!=order or row['method']=='direct':
                    continue
                group='all' if mode=='all' else row['method']
                k=conversion(subset,group)
                volume=k*row['logical_bytes']
                ms=projected(coeff,k,row)
                results[row['case'],row['method']]=ms
                if eligible(row):
                    time_errors.append(ms/row['gpu_ms']-1)
                    volume_errors.append(volume/row['dram_bytes']-1)
                    estimates.append(dict(conversion=mode,case=row['case'],n=order,method=row['method'],
                                          training_rows=sum(group in ('all',r['method']) for r in subset),
                                          k=k,estimated_bytes=volume,dram_bytes=row['dram_bytes'],
                                          estimated_ms=ms,gpu_ms=row['gpu_ms']))
        wins=0
        for case,candidate,control,source in pairs():
            left=results[case,candidate]
            right=results[case,control]
            forecast=100*(1-left/right)
            measured=json.loads((GRID/source).read_bytes())['summary']['gpu_saved_pct']
            correct=int(measured*forecast>0)
            wins+=correct
            predictions.append(dict(conversion=mode,case=case,candidate=candidate,control=control,
                                    actual_pct=measured,held_pct=forecast,correct=correct))
        rms=lambda errors:100*sqrt(mean(x*x for x in errors))
        tests.append(dict(conversion=mode,dram_rms_pct=rms(volume_errors),
                          time_rms_pct=rms(time_errors),median_abs_pct=100*median(map(abs,time_errors)),
                          max_abs_pct=100*max(map(abs,time_errors)),correct=wins,comparisons=20))
    return [('conversion',profile),('projected',estimates),('projected_pairs',predictions),('deployment',tests)]


def summary(rows):
    observations={(r['case'],r['method']):r for r in rows}
    train=[r for r in rows if eligible(r)]
    orders=sorted({r['n'] for r in train})
    assert (len(rows),len(train),len(orders))==(31,27,8)
    scores=[]
    comparisons=[]
    folds=[]
    for model in MODELS:
        full=fit(train,model)
        held={n:fit([r for r in train if r['n']!=n],model) for n in orders}
        for n,h in held.items():
            folds.append(dict(model=model,held_order=n,**{'ps_'+k:h.get(k) for k in FEATURE}))
        errs=[]
        ins=[]
        for row in train:
            y=predict(full,row)
            z=predict(held[row['n']],row)
            if model==PRIMARY:
                row.update(fit_ms=y,held_ms=z)
            ins.append(y/row['gpu_ms']-1)
            errs.append(z/row['gpu_ms']-1)
        trials=[]
        for case,left,right,source in pairs():
            a,b=observations[case,left],observations[case,right]
            assert a['n']==b['n']
            coeff=held[a['n']]
            measured=json.loads((GRID/source).read_bytes())['summary']['gpu_saved_pct']
            forecast=100*(1-predict(coeff,a)/predict(coeff,b))
            item=dict(model=model,case=case,candidate=left,control=right,
                      actual_pct=measured,held_pct=forecast,correct=int(measured*forecast>0))
            trials.append(item)
            comparisons.append(item)
        assert len(trials)==20
        c=full.get('C',0)
        feature=model[-1]
        weight=full[feature]/c if c and model in ('CV','CD','CL') else None
        rms=lambda values:100*sqrt(mean(v*v for v in values))
        scores.append(dict(model=model,**{'ps_'+k:full.get(k) for k in FEATURE},
                    ops_per_byte=weight,fit_rms_pct=rms(ins),held_rms_pct=rms(errs),
                    held_median_abs_pct=100*median(map(abs,errs)),
                    held_max_abs_pct=100*max(map(abs,errs)),
                    held_correct=sum(t['correct'] for t in trials),comparisons=len(trials)))
    return scores,comparisons,folds


def csv_bytes(items):
    out=StringIO()
    writer=csv.DictWriter(out,fieldnames=list(items[0]),lineterminator='\n')
    writer.writeheader()
    for row in items:
        writer.writerow({k:round(v,8) if isinstance(v,float) else v for k,v in row.items()})
    return out.getvalue().encode()


def check(write=False,replay=None,output=HERE):
    counts.verify()
    dense_counts.verify()
    data,controls=archive(replay)
    rows=[r for case in CASES if case in data for r in observe(case,data[case])]
    products=[('observations',rows),('stream',controls)]
    if len(data)==len(CASES):
        scores,comparisons,folds=summary(rows)
        products.extend(deployment(rows))
        # Separate sensitivity using the two event timings collected adjacent
        # to counter passes. These clocks do not replace the balanced trials.
        fresh=[dict(r,gpu_ms=r['fresh_ms']) for r in rows]
        fresh_scores,_,_=summary(fresh)
        products.extend([('scores',scores),('predictions',comparisons),
                         ('folds',folds),('fresh_scores',fresh_scores)])
        print(csv_bytes(scores).decode(),end='')
        print('Verified 31 configurations, 27 calibration rows, 8 held orders and 20 comparisons.')
    else:
        print('Verified',len(rows),'configurations. Full calibration requires all orders.')
    if replay:
        output.mkdir()
    for name,items in products:
        path=output/(name+'.csv')
        content=csv_bytes(items)
        if write or replay:
            path.write_bytes(content)
        assert path.read_bytes()==content,path


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    parser.add_argument('--replay',type=Path,help='fresh capture with sanity check first')
    parser.add_argument('--output',type=Path,help='new directory for replay tables')
    args=parser.parse_args()
    if not __debug__ or bool(args.output)!=bool(args.replay) or args.write and args.replay:
        parser.error('Enable assertions. Pair --replay and --output, or use --write on the archive.')
    check(args.write,args.replay,args.output or HERE)
