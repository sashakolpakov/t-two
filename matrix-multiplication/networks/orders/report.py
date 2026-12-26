"""Collect the paired full-product comparisons and calculate cycle costs separately."""
import argparse
from collections import Counter
import csv
from functools import cache
from io import StringIO
import json
import math
from pathlib import Path
import sys

import blocks
import dense

ROOT = Path(__file__).resolve().parent
NET = ROOT.parent
PREFIX_INDEX = 'bridge/grid/leaf10/prefix.csv'
sys.path.insert(0,str(NET/'sparse'))
import depths
import rank_certificate
import weighted_cycle
sys.path.insert(0,str(NET/'bridge/grid'))
import selected
sys.path.insert(0,str(NET/'bridge/grid/traffic'))
import check_cycle
import tiled_check
sys.path.insert(0,str(NET/'bridge/grid/leaf10'))
import confirmation


def table(source):
    with (NET/source).open(newline='') as f:
        return list(csv.DictReader(f))


def load(source):
    return json.loads((NET/source).read_bytes())


def extra():
    for row in table('repeat-hs2/warmups.csv'):
        if (row['session'],row['clock'],row['subset'])==('extended','gpu','all'):
            yield dense._row('A6000',10240,'GG','D2','HS2','Six warm-ups',
                             'repeat-hs2/warmups.csv',pct=row['saved_pct'],wins=row['wins'],
                             rounds=row['rounds'],candidate_ms=row['d2_ms'],control_ms=row['hs2_ms'])
    for source,candidate,control in [('native','Interleaved D2','HS2'),
                                     ('lt','Interleaved D2 Lt','HS2 Lt'),
                                     ('weave','Overlapped D2','HS2 Lt')]:
        path='locality/'+source+'.json'
        yield dense._row('A6000',10240,'GG',candidate,control,'Schedule development',path,
                         **dense._cuda_pair(NET,path,10240))


def metal_archive():
    """Keep predecessor dense methods and small integer checks in a separate view."""
    trials=('basis','cycle','direct','fragment','half','plane','quadrant','register','seven','strip','wide')
    for name in trials:
        source=f'../{name}-trials/summary.csv'
        for x in table(source):
            session=' · '.join(filter(None,[name, x.get('cohort'),x.get('distribution')]))
            yield dict(family='M5 archive', device='M5', product='GG', n=int(x['n']),
                       candidate=x['candidate'], control=x['reference'], session=session,
                       rounds=int(x['rounds']), wins=int(x['gpu_wins']), pct=float(x['gpu_saved_pct']),
                       candidate_ms=float(x['gpu_candidate_ms']),control_ms=float(x['gpu_reference_ms']),
                       source=source, ops=float(x['ops_saved_pct']))
    for x in table('../compact-trials/summary.csv'):
        n=int(x['order'])
        path=f"../compact-trials/{'lift' if n<2000 else 'wide'}-{n}-{x['seed']}.json"
        raw=load(path)
        stats=dense._paired([raw['samples_ms']],'wide_reg',x['reference'])
        assert abs(stats['pct']-float(x['gpu_saved_pct']))<0.000006
        yield dict(family='M5 archive',device='M5',product='GG',n=n,candidate='wide_reg',
                   control=x['reference'],session='compact · '+('integer' if raw['integer'] else 'Gaussian'),
                   source=path,**stats)
    nine=table('../nine-trials/summary.csv')
    for x in nine:
        if x['method']=='nine':
            continue
        a,=[r for r in nine if r['n']==x['n'] and r['method']=='nine']
        yield dict(family='M5 archive',device='M5',product='GG',n=int(x['n']),candidate='nine',
                   control=x['method'],session='nine · rounded ratio',source='../nine-trials/summary.csv',
                   candidate_ms=float(a['gpu_ms']),control_ms=float(x['gpu_ms']),
                   wins=int(x['nine_wins']),rounds=int(x['rounds']),pct=100*(1-float(x['nine_over_method'])))
    for x in table('../cycle-gpu/summary.csv'):
        for method in ('standard','fixed3','mps'):
            yield dict(family='M5 archive',device='M5',product='GG',n=int(x['n']),candidate='cycle',
                       control=method,session='cycle GPU',source='../cycle-gpu/summary.csv',
                       candidate_ms=float(x['gpu_cycle_ms']),control_ms=float(x[f'gpu_{method}_ms']),
                       wins=int(x[f'gpu_wins_{method}']),rounds=int(x['pairs']),
                       ops=float(x['ops_saved_pct']) if method=='standard' else None,
                       pct=100*(1-float(x[f'gpu_vs_{method}'])))


def block_sparse():
    def entry(q,side,x,candidate,control,session,source,ops,ms):
        return dict(family='Block sparse',device='A6000',product='SS',n=q*side,q=q,side=side,
                    candidate=candidate,control=control,session=session,pct=float(x['gpu_saved_pct']),
                    rounds=int(x['rounds']),wins=int(x['gpu_wins']),candidate_ms=float(ms),
                    control_ms=float(x['gpu_direct_ms']),source=source,ops=ops)
    for x in table('sparse/summary.csv'):
        q,side=int(x['q']),int(x['block_side'])
        assert int(x['order'])==q*side
        yield entry(q,side,x,'Signed 1','Direct paths','Original','sparse/summary.csv',
                    float(x['ops_saved_pct']),x['gpu_signed_ms'])
    for x in table('sparse/variants.csv'):
        if x['source']=='bsr-a6000.json':
            continue  # same 4096 timing in summary.csv
        name={'original':'Signed 1','views':'Signed 1, views','two':'Signed 2'}[x['method']]
        side=int(x['block'])
        assert int(x['order'])==16*side
        yield entry(16,side,x,name,'Direct paths','Depth study','sparse/'+x['source'],
                    float(x['ops_saved_pct']),x['gpu_candidate_ms'])
    for x in table('sparse/compact/summary.csv'):
        side=int(x['block'])
        m=x['method']
        level=int(m[-1]) if m[0]!='v' else 1
        pricing={r['method']:float(r['saved_pct']) for r in depths.rows(side,(32,32,64,48))}
        ops=None if m[0]=='v' else pricing[f'signed{level}']
        candidate={'v':'Vertex group '+m[1:], 'l':f'Per path {level}', 't':f'Transposed {level}',
                   'c':f'Cyclic {level} '+('TN' if len(m)==3 else 'NN')}[m[0]]
        control={'batch':'Direct paths','lt':'Direct per path','paid0':'Direct six NN',
                 'paid1':'Direct six TN','free0':'Direct preordered NN','free1':'Direct preordered TN'}[x['control']]
        session='Free layout test' if x['control'].startswith('free') else 'Layout study'
        yield entry(16,side,x,candidate,control,session,'sparse/compact/'+x['file'],ops,x['gpu_signed_ms'])


def scalar():
    for case in load('sparse/csr-series.json')['cases']:
        for length in sorted({r['count'] for r in case['trials']}):
            rows=[r['methods'] for r in case['trials'] if r['count']==length]
            times=[{k:[v['total_ms']] for k,v in r.items()} for r in rows]
            yield dict(family='Scalar CSR',device='A6000',n=8192,product='SS',candidate='Reuse, build included',
                       control='Fresh CuPy', session=f"Mask {case['seed']}",clock='Wall',calls=length,ops=0.,
                       source='sparse/csr-series.json',**dense._paired(times,'reuse','fresh'))
    for case in load('sparse/csr-reuse.json')['cases']:
        for clock in ('gpu','wall'):
            times=[{k:[v[clock+'_ms']] for k,v in r['calls'].items()} for r in case['rounds']]
            yield dict(family='Scalar CSR',device='A6000',n=8192,product='SS',candidate='Reuse, build excluded',
                       control='Fresh CuPy',session=f"Mask {case['seed']}",clock=clock.upper() if clock=='gpu' else 'Wall',
                       calls=1,ops=0.,source='sparse/csr-reuse.json',**dense._paired(times,'reuse','fresh'))


def counts(rows):
    """D2 within the largest complete core. Accumulate the remaining paths directly."""
    shapes=sorted({(r['n'],r['q'],r['side']) for r in rows if r['family']=='Block sparse'})
    for n,q,L in shapes:
        assert n==q*L and L%16==0
        cycle=[(i,(i+1)%q) for i in range(q)]
        cert=rank_certificate.certificate(cycle,cycle)
        assert cert['rank_lower']==4*q
        support=(2*q,2*q,4*q,3*q)
        costs={r['method']:r for r in depths.rows(L,support)}
        direct=costs['direct']['total']
        assert direct==q*(8*L-3)*L**2
        f=L-L%20
        core={r['method']:r for r in depths.rows(f,support)}
        # For core outputs add (L-f) products into an existing accumulator per path.
        # For output strips outside the core evaluate all contributing dots.
        fringe=2*4*q*f*f*(L-f)+(L*8*q-3*q)*(L*L-f*f)
        assert core['direct']['total'] + fringe == direct
        d2=core['D2']['total']+fringe
        assert direct-d2==q*(1604*f-69398)*(f//20)**2
        classic=(2*n-1)*n*n
        hs=costs['signed3']['total']
        yield dict(n=n,groups=q,block=L,zero_pct=100*(1-2/q),whole_block_rank=4*q,
                   classical_dense_ops=classic,direct_sparse_ops=direct,
                   direct_sparse_vs_classical_dense_pct=100*(1-direct/classic),
                   one_vs_direct_pct=float(costs['signed1']['saved_pct']),
                   two_vs_direct_pct=float(costs['signed2']['saved_pct']),
                   three_vs_direct_pct=float(costs['signed3']['saved_pct']),
                   d2_core=f,d2_leaf=f//20,d2_ops_with_fringe=d2,d2_vs_direct_pct=100*(1-d2/direct),
                   d2_vs_three_pct=100*(1-d2/hs))


def mask_saving(row):
    """Price the five disjoint output row pairs of hexagon_masks.groups."""
    product = row['product']
    n = row['n']
    assert n in (10240, 20480)
    w, h, m = n//10, n//8, n//20
    t, d, cubes = {'TG': (280, 100, 25), 'TU': (154, 64, 10), 'TT': (80, 44, 5)}[product]
    direct = w*w*(2*w*t-d)
    candidate = direct - cubes*w*w*(2*w-15)
    hs2 = (686*h+1331)*h*h
    if row['device'] == 'M5':
        assert n == 10240 and row['control'] != 'D2'
        hs2 = 1318879232000
    cost = {'Admissible paths': direct, 'HS2': hs2, 'D2': (7980*m+30121)*m*m}
    return 100*(1-candidate/cost[row['control']])


def matched():
    """One GPU observation per matched pair. Reprice the actual circuit in each row."""
    cycle=weighted_cycle.layout(20261222)
    single=(1,1,1,1)
    files=(('M5','metal/summary.csv'),('M5','metal/summary-wide.csv'),
           ('A6000','cuda/matched/summary.csv'),('A6000','grid/summary.csv'))
    dense_selection='grid/selected-10240.csv'
    metal_selection='grid/m5/summary.csv'
    files+=(('A6000',dense_selection),('M5',metal_selection))
    seen=set()
    # The devices cover the same one-level pairs, split over two Metal files.
    one_level={'M5':set(),'A6000':set()}
    weighted=set()
    for device,filename in files:
        source='bridge/'+filename
        records=table(source)
        assert records, source
        for x in records:
            n=int(x['n'])
            q,side=int(x['q']),int(x['width'])
            assert q in (1,16) and n==q*side
            graph=single if q==1 else cycle
            candidate,control=x['candidate'],x['control']
            prices={'direct':weighted_cycle.signed(graph,side,0)}
            labels={'direct':'Direct' if q==1 else 'Direct paths'}
            if filename in ('grid/summary.csv',dense_selection,metal_selection):
                assert candidate=='weighted' and control in ('direct','signed')
                t,leaf=int(x['t']),int(x['leaf'])
                if filename==dense_selection:
                    assert len(records)==1 and control=='signed'
                    assert (q,n,side,t,leaf)==(1,10240,10240,32,5)
                    section='§16'
                else:
                    # §20.10 at S = 2048. Both supports have x = (a+b+D)/T > 1.
                    a,b,paths,outputs=graph
                    assert paths<a+b+outputs<=3*paths
                    assert (side,t,leaf)==(2048,16,4)
                    if filename==metal_selection:
                        assert len(records)==1 and (q,control)==(1,'direct')
                    else:
                        weighted.add((q,control))
                    section='§20.10'
                grid=weighted_cycle.weighted(cycle,side,t)
                assert grid['leaf']==leaf
                prices['weighted']=grid['weighted_dense_ops' if q==1 else 'weighted_ops']
                prices['signed'],depth=min((weighted_cycle.signed(graph,side,j),j)
                    for j in range(side.bit_length()) if side%2**j==0)
                if filename==dense_selection:
                    assert (depth,prices['signed'],prices['weighted'])==(10,705558976900,505508808975)
                else:
                    assert depth==8
                assert int(x['depth'])==(depth if control=='signed' else 0)
                labels.update(weighted=f'Weighted grid t={t}',signed=f'Signed {depth}')
                session=f"{section} · m={grid['m']} · leaf {leaf}"
            else:
                assert side%2==0
                assert (control,candidate)==('direct','shared') or (
                    q==16 and (control,candidate) in {('direct','independent'),('independent','shared')})
                paths,outputs=graph[2:]
                prices['shared']=weighted_cycle.signed(graph,side,1)
                prices['independent']=paths*weighted_cycle.signed(single,side,1)+(paths-outputs)*side**2
                labels.update(shared='Shared signed 1',independent='Independent signed 1')
                session='Control · one signed level'
                one_level[device].add((q,side,control,candidate))
            key=(device,q,side,labels[candidate],labels[control],session)
            assert key not in seen, key
            seen.add(key)
            assert prices[candidate]==int(x['candidate_ops']) and prices[control]==int(x['control_ops']), key
            saving=100*(1-prices[candidate]/prices[control])
            assert abs(saving-float(x['ops_saved_pct']))<1e-6, key
            yield dict(family='Matched runs',device=device,n=n,product='GG' if q==1 else 'SS',
                       q=q,side=side,candidate=labels[candidate],control=labels[control],
                       session=session,source=source,ops=saving,pct=float(x['gpu_saved_pct']),
                       rounds=int(x['rounds']),wins=int(x['gpu_wins']),
                       candidate_ms=float(x['gpu_candidate_ms']),control_ms=float(x['gpu_control_ms']))
    assert one_level['M5']==one_level['A6000']
    assert weighted=={(q,c) for q in (1,16) for c in ('direct','signed')}


@cache
def sweep_costs(q, side):
    """Select the exact uncut grid and reprice each control on the same support."""
    cycle=weighted_cycle.layout(20261222)
    graph=(1,1,1,1) if q==1 else cycle
    if side==2048:
        section='§20.10'
        choice,best=selected.shared(q,side)
        t,m=16,3
    else:
        section='§16'
        assert q==1 and side in (8192,10240,12288,14336,16384,20480)
        choice=selected.dense(side)
        best,_=selected.cycle_bound.reference(side,6)
        t,m=32,5
    grid=weighted_cycle.weighted(cycle,side,t)
    cost=grid['weighted_dense_ops' if q==1 else 'weighted_ops']
    assert choice==dict(n=q*side,core=side,split=0,t=t,m=m,leaf=grid['leaf'],ops=cost)
    signed,depth=min((weighted_cycle.signed(graph,side,j),j)
                     for j in range(side.bit_length()) if side%2**j==0)
    assert signed==best
    return section,choice,depth,dict(signed=signed,direct=weighted_cycle.signed(graph,side,0),original=cost)


def carrier_sweep():
    """Keep separate M5 and A6000 trials, including partial CUDA sweeps."""
    yield from sweep_rows('M5','bridge/grid/m5/shuffle.csv')
    index='bridge/grid/sweep.csv'
    if (NET/index).is_file():
        yield from sweep_rows('A6000',index)
    yield from sweep_rows('A6000',PREFIX_INDEX)
    yield from cycle_pairs('cycle','Shared projection','Register joins',
                           'input copies removed',check_cycle.events)
    yield from cycle_pairs('tiled','Cache-tiled','Shared projection',
                           'cache tiling',tiled_check.events)


def fresh_seeds():
    """Keep both pairs per order separate from tuning runs and from each other."""
    for n in (16384,20480,32768):
        source=f'bridge/grid/leaf10/confirm-{n}.json'
        trials=confirmation.verify(load(source),n,archived=True)
        assert sorted(trial['control'] for trial in trials)==['direct','signed']
        q=16 if n==32768 else 1
        side=n//q
        section,choice,depth,prices=sweep_costs(q,side)
        method='Cache-tiled' if q==16 else 'Prefix tiles'
        labels={'signed':f'Fused Strassen {depth}', 'direct':'Direct paths' if q==16 else 'cuBLAS'}
        for trial in trials:
            x=confirmation.summarize(trial)
            control=x['control']
            assert trial['choice']==choice and (x['q'],x['width'],x['n'])==(q,side,n)
            assert (x['seeds'],x['rounds'])==(3,12)
            assert x['depth']==(depth if control=='signed' else 0)
            assert (x['candidate_ops'],x['control_ops'])==(choice['ops'],prices[control])
            yield dict(family='Fresh seeds',session='Fresh seeds',device='A6000',
                       product='SS' if q==16 else 'GG',n=n,q=q,side=side,
                       candidate=f"{method} · weighted t={choice['t']} ({section})",
                       control=labels[control],source=source,ops=x['ops_saved_pct'],
                       pct=x['gpu_saved_pct'],rounds=x['rounds'],wins=x['gpu_wins'],
                       candidate_ms=x['gpu_candidate_ms'],control_ms=x['gpu_control_ms'])


def cycle_pairs(stem,method,previous,session,audit):
    """Report separately timed pairs at the same cycle order, outside the traffic fit."""
    source=f'bridge/grid/traffic/{stem}-events.json'
    data=load(source)
    section,choice,depth,prices=sweep_costs(16,2048)
    assert data['device']=='NVIDIA RTX A6000' and data['choice']==choice
    audited={r['control']:r for r in audit(data)}
    labels={'signed':f'Fused signed {depth}', 'previous':f'{previous} · weighted t=16',
            'direct':'Direct paths'}
    assert audited.keys()==labels.keys()
    for name,label in labels.items():
        samples=[case['pairs'][name]['gpu_ms'] for case in data['cases']]
        stats=dense._paired(samples,'weighted',name)
        check=audited[name]
        assert stats==dict(rounds=8,wins=check['gpu_wins'],pct=check['gpu_saved_pct'],
                           candidate_ms=check['gpu_grid_ms'],control_ms=check['gpu_control_ms'])
        price=prices['original' if name=='previous' else name]
        yield dict(family='Carrier sweep',device='A6000',product='SS',n=choice['n'],q=16,
                   side=choice['core'],candidate=f'{method} · weighted t=16',control=label,
                   session=f"{section} · m={choice['m']} · leaf {choice['leaf']} · {session}",
                   source=source,ops=100*(1-choice['ops']/price),**stats)


def sweep_rows(device,index):
    metal=device=='M5'
    prefix=index==PREFIX_INDEX
    shuffles={'shuffle.json':'direct','pair-shuffle.json':'original'}
    prefixes={'prefix-16384.json','prefix-20480.json'}
    seen=set()
    for x in table(index):
        name=x['source']
        assert name not in seen, name
        seen.add(name)
        q,n,side=int(x['q']),int(x['n']),int(x['width'])
        assert q in (1,16) and n==q*side and x['candidate']=='weighted', name
        control=x['control']
        assert control in (('direct','original') if metal else ('direct','signed'))
        if metal:
            assert q==1 and n==2048 and shuffles.get(name)==control, name
            method='SIMD shuffles'
        elif prefix:
            assert device=='A6000' and q==1 and control=='signed'
            assert name==f'prefix-{n}.json' and name in prefixes, name
            method='Prefix tiles'
            fused=True
        elif name in (f'higher-{n}.json',f'pairedfusion-{n}.json'):
            assert q==1 and control=='signed'
            method='First-digit bands'
            fused=name.startswith('pairedfusion-')
        else:
            assert side==2048
            fused=name==f'both-{q}.json'
            assert (fused and control=='signed') or name==f'fused-{q}-{control}.json', name
            method='Register joins'
        section,choice,depth,prices=sweep_costs(q,side)
        t,leaf=choice['t'],choice['leaf']
        assert (int(x['t']),int(x['leaf']))==(t,leaf)
        assert int(x['depth'])==(depth if control=='signed' else 0)
        assert int(x['candidate_ops'])==choice['ops'] and int(x['control_ops'])==prices[control]
        saved=100*(1-choice['ops']/prices[control])
        assert abs(saved-float(x['ops_saved_pct']))<1e-6, name
        source=str(Path(index).with_name(name))
        data=load(source)
        # Check the receipt as well as the index. The schedules at a
        # given order share arithmetic but carry separate timing rounds.
        if metal:
            assert all(r['native']['device']=='Apple M5' for r in data['cases'])
            if control=='original':
                assert data['counts']['original']==data['counts']['weighted']
                assert all(r['errors']['original']==r['errors']['weighted'] for r in data['cases'])
        else:
            assert 'A6000' in data['device']
            if prefix:
                assert depth==11 and data['variant']=='prefix-tiles' and data['choice']==choice
            elif method=='First-digit bands':
                assert data['variant']==name.split('-')[0] and data['choice']==choice
            else:
                assert data['implementation']=='fused_xy'
                assert (data.get('variant')=='shared_final_split')==fused
        assert data['counts']['m']==choice['m']
        assert selected.ag.summarize(data)==data['summary'], name
        assert set(x)=={'source',*data['summary']}
        for key,value in data['summary'].items():
            assert type(value)(x[key])==value, (name,key)
        if metal:
            label='Original W16' if control=='original' else 'Direct MPS'
        elif control=='direct':
            label='Direct' if q==1 else 'Direct paths'
        else:
            label=('Fused' if fused else 'Original')+f' signed {depth}'
        yield dict(family='Carrier sweep',device=device,product='GG' if q==1 else 'SS',
                   n=n,q=q,side=side,candidate=f'{method} · weighted t={t}',control=label,
                   session=f"{section} · m={choice['m']} · leaf {leaf}",source=source,
                   ops=saved,pct=float(x['gpu_saved_pct']),rounds=int(x['rounds']),
                   wins=int(x['gpu_wins']),candidate_ms=float(x['gpu_candidate_ms']),
                   control_ms=float(x['gpu_control_ms']))
    if metal:
        assert seen==set(shuffles)
    if prefix:
        assert seen==prefixes


def traffic():
    """Attach the A6000 calibration to the viewer without duplicating timing pairs."""
    source='bridge/grid/traffic/observations.csv'
    if not (NET/source).is_file():
        return []
    projections={(r['case'],r['method']):float(r['estimated_ms'])
                 for r in table('bridge/grid/traffic/projected.csv') if r['conversion']=='family'}
    records=[]
    seen=set()
    for raw in table(source):
        case,method=raw['case'],raw['method']
        key=case,method
        assert key not in seen, key
        seen.add(key)
        n,q=int(raw['n']),int(raw['q'])
        if case in ('single','cycle'):
            assert q==(16 if case=='cycle' else 1) and n==q*2048, key
            assert method in ('weighted','weighted_fused','signed','signed_fused','direct'), key
        else:
            assert q==1 and case==str(n) and method in ('bands','signed','signed_fused'), key
        _,choice,depth,prices=sweep_costs(q,n//q)
        expected=choice['ops'] if method in ('weighted','weighted_fused','bands') else prices[method.removesuffix('_fused')]
        assert float(raw['ops'])==expected, key
        # Both 2,048 cases have their own timings. Repeated signed controls
        # from the bands study do not enter the calibration a second time.
        excluded=method=='direct' or (case=='2048' and method in ('signed','signed_fused'))
        row=dict(case=case,n=n,q=q,method=method,ops=expected,t=choice['t'],depth=depth)
        for field in ('logical_bytes','read_bytes','write_bytes','dram_bytes','l2_bytes',
                      'gpu_ms','fresh_ms','fit_ms','held_ms'):
            value=raw[field]
            blank=(field=='logical_bytes' and method=='direct') or (field in ('fit_ms','held_ms') and excluded)
            assert (value=='')==blank, (key,field)
            row[field]=None if blank else float(value)
            assert blank or (math.isfinite(row[field]) and row[field]>0), (key,field)
        row['projected_ms']=projections.get(key)
        assert (row['projected_ms'] is None)==excluded,key
        assert row['read_bytes']+row['write_bytes']==row['dram_bytes']
        records.append(row)
    assert set(projections)<=seen and len(records)==31
    return records


def timings():
    data=[]
    for records in (block_sparse(),scalar(),dense.rows(NET),extra(),blocks.rows(NET),
                    metal_archive(),matched(),carrier_sweep(),fresh_seeds()):
        for row in records:
            assert (NET/row['source']).is_file()
            assert 0<=row['wins']<=row['rounds'] and row['rounds']>0
            assert row['candidate_ms']>0 and row['control_ms']>0 and math.isfinite(row['pct'])
            if row['family']=='Dense' and row['candidate'].startswith(('D2','Grouped','Pipelined','Overlapped','Interleaved')) and row['control'] in ('HS2','HS2 Lt'):
                n=row['n']
                assert n%80==0
                m,h=n//20,n//8
                row['ops']=100*(1-(7980*m+30121)*m*m/((686*h+1331)*h*h))
                if row['device']=='M5':
                    assert n==10240
                    row['ops']=100*(1-990047371264/1318879232000)
            if row['family'] == 'Masks':
                row['ops'] = mask_saving(row)
            if row['family'] == 'Dense' and row['control'] == 'Original D2':
                row['ops'] = 0.
            data.append(dict(clock='GPU',q=None,side=None,ops=None,calls=None)|row)
    return sorted(data,key=lambda r:(r['n'],r['device'],r['product'],r['candidate'],r['control'],r['session']))


def csv_text(rows):
    buf=StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    for row in rows:
        w.writerow({k:round(v,8) if isinstance(v,float) else v for k,v in row.items()})
    return buf.getvalue()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    if not __debug__:
        parser.error('enable assertions')
    rows=timings()
    theory=list(counts(rows))
    graph=weighted_cycle.layout(20261222)
    comparisons=[weighted_cycle.compare(graph,side) for side in weighted_cycle.SIDES]
    assert csv_text(comparisons) == (NET/'sparse/weighted-cycle.csv').read_text()
    grid=[r for r in comparisons if r['block'] != 8192]
    assert [r['block'] for r in grid] == [r['block'] for r in theory if r['groups']==16]
    print(dict(Counter(r['family'] for r in rows)),len(rows),len(set(r['n'] for r in rows)))
    html=(ROOT/'template.html').read_text().replace('@@ROWS@@',json.dumps(rows,allow_nan=False,ensure_ascii=False)).replace('@@COUNTS@@',json.dumps(theory,allow_nan=False))
    html=html.replace('@@GRID@@',json.dumps(grid,allow_nan=False))
    html=html.replace('@@TRAFFIC@@',json.dumps(traffic(),allow_nan=False))
    for name,content in (('timings.csv',csv_text(rows)),('cycle-costs.csv',csv_text(theory)),('all-orders.html',html)):
        if args.write:
            (ROOT/name).write_bytes(content.encode())
        assert (ROOT/name).read_bytes()==content.encode(),name
