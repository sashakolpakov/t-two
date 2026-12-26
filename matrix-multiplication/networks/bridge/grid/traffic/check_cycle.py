"""Audit the shared projections separately from the original calibration."""
import argparse
import json
import re
from math import isfinite
from pathlib import Path
from statistics import median

import project_cycle as pc
import calibrate as cal

HERE=pc.HERE
EVENTS=HERE/'cycle-events.json'
COUNTERS=HERE/'cycle-counters.json'
LABELS=('previous','weighted','signed')


def logical():
    a=cal.counts.counts(16,'weighted_fused')
    b=cal.counts.counts(16,'signed_fused')
    # Only global FP32 array reads and writes. The shared planes are on chip.
    delta=4*16*48*(31969861+60519016)
    copies=8*16*32*(2955488+2756584)
    assert a['bytes']-delta-copies==388282044416
    return dict(previous=a,weighted=dict(ops=a['ops'],bytes=a['bytes']-delta-copies),signed=b)


def common(d,profile,*,pins=pc.pins,projection_key='plan'):
    assert d['profile'] is profile and d['tf32'] is False and d['source_sha256']==pins()
    assert d['start']<d['end'] and d['plan_ms']>0
    spec,best=pc.selected.shared(16,2048)
    assert d['choice']==spec and d['counts']==pc.ag.counts(16,16,4)
    assert best==d['counts']['signed']['ops'] and spec['ops']==d['counts']['weighted']['ops']
    for i,(seed,row) in enumerate(zip(pc.ag.schedule.SEEDS,d['cases'],strict=True)):
        assert row['seed']==seed and row['inputs']==pc.expected(i)[0]
        assert row['entries']==48*2048**2 and all(0<t< float('inf') for t in row['build_ms'].values())
        meta=row[projection_key]
        assert meta['tile']==list(pc.projection.TILE)
        assert (meta['blocks'],meta['threads'],meta['shared'],meta['launches'])==(101885,576,65664,33)
        wires=meta['wires']
        assert wires['vector'] and wires['extra_numerical_bytes']==0
        for x,n,k in zip(wires['slots'],(2955488,2756584),('alpha','beta'),strict=True):
            assert x['copies_skipped_per_block']==n and x['blocks']==32 and x['stars_per_block']==3420706
            assert x['logical_bytes_eliminated']==n*32*16*8
            assert x['retained_ops_per_lane']+60519016-31969861==d['counts'][k]
        assert wires['logical_bytes_eliminated']==23396646912
        assert meta['extra_table_bytes']==wires['extra_allocated_bytes']+4*(101885*(1+324*4+36)+256*36*19)
    assert d['cases'][0][projection_key]==d['cases'][1][projection_key]
    assert d['cases'][0]['plan']==d['cases'][1]['plan']


def events(d,archived=True,*,verify=common):
    """Require the archived FP32 output bytes even for standalone timing runs.

    The direct cuBLAS path has no counter sample. All four methods have
    FP64-checked reference digests for both seeds in project_cycle.expected.
    """
    verify(d,False)
    for i,row in enumerate(d['cases']):
        pairs=row['pairs']
        _,expected=pc.expected(i)
        assert tuple(pairs)==(pc.CONTROLS if not i else pc.CONTROLS[::-1])
        assert 0<row['norm']<float('inf')
        for control,p in pairs.items():
            assert p['warmups']==2 and p['order']==pc.ag.orders(row['seed'],control,4)
            assert p['errors']==p['replay'] and set(p['errors'])=={control,'weighted'}
            for name,e in p['errors'].items():
                assert 0<=e['relative_frobenius']<pc.ag.TOLERANCE and 0<=e['max_absolute']<float('inf')
                assert re.fullmatch('[0-9a-f]{64}',e['sha256'])
                assert e['sha256']==expected[name]['sha256'], (
                    f"{name} output SHA-256 differs from the archived A6000 result "
                    f"for seed {row['seed']}. Exact replay requires matching output bytes.")
                if archived:
                    assert e==expected[name]
                for field in ('gpu_ms','wall_ms'):
                    values=p[field][name]
                    assert len(values)==4 and all(isfinite(v) and v>0 for v in values)
            assert p['errors']['weighted']==pairs['previous']['errors']['previous']
    result=[]
    for control in pc.CONTROLS:
        record=dict(control=control)
        for clock in ('gpu','wall'):
            a,b=([v for row in d['cases'] for v in row['pairs'][control][clock+'_ms'][m]]
                 for m in (control,'weighted'))
            pct=[100*(1-y/x) for x,y in zip(a,b,strict=True)]
            record.update({clock+'_control_ms':median(a),clock+'_grid_ms':median(b),
                           clock+'_saved_pct':median(pct),clock+'_wins':sum(v>0 for v in pct),
                           clock+'_min_pct':min(pct),clock+'_max_pct':max(pct)})
        result.append(record)
    return result


def counters(d,*,verify=common):
    verify(d,True)
    keys=pc.capture.counters.METRICS
    assert tuple(d['metrics'])==keys and d['cupti']>0
    sanity=d['sanity']
    assert sanity['per_direction']==2**28 and len(sanity['samples'])==3
    assert all(abs(s[keys[2]]/2**29-1)<0.02 for s in sanity['samples'])
    volume={}
    for i,row in enumerate(d['cases']):
        obs=row['observations']
        assert tuple(obs)==(LABELS if not i else LABELS[::-1])
        for method,o in obs.items():
            assert o['sha256']==pc.expected(i)[1][method]['sha256']
            assert len(o['samples'])==2 and 0<o['gpu_ms']<float('inf')
            for s in o['samples']:
                assert s['sha256']==o['sha256'] and all(type(s[k]) is int and s[k]>0 for k in keys)
    for method in LABELS:
        samples=[s for r in d['cases'] for s in r['observations'][method]['samples']]
        read,write,l2=(median(s[k] for s in samples) for k in keys)
        totals=[s[keys[0]]+s[keys[1]] for s in samples]
        volume[method]=dict(read_bytes=read,write_bytes=write,dram_bytes=read+write,
                            l2_bytes=l2,dram_min=min(totals),dram_max=max(totals))
    return volume


def transfer(pairs,volume,*,bills=logical):
    """Refit the original n=32768 fold without using any of the new observations."""
    original,_=cal.archive()
    training=[r for case in cal.CASES if case!='cycle' for r in cal.observe(case,original[case])
              if cal.eligible(r)]
    assert len(training)==23 and all(r['n']!=32768 for r in training)
    fits={m:cal.fit(training,m) for m in ('CV','CD','CDL')}
    times={p['control']:p['gpu_control_ms'] for p in pairs}
    times['weighted']=pairs[0]['gpu_grid_ms']
    rows=[]
    for method,bill in bills().items():
        row=dict(method=method,ops=bill['ops'],logical_bytes=bill['bytes'],
                 **volume[method],gpu_ms=times[method])
        for k,f in fits.items():
            ms=cal.predict(f,row)
            row[k+'_ms']=ms
            row[k+'_error_pct']=100*(ms/times[method]-1)
        rows.append(row)
    return rows


def match_outputs(events_data,profile):
    """Match the actual paired timing digests to the separate hardware replay."""
    for row,sample in zip(events_data['cases'],profile['cases'],strict=True):
        assert row['inputs']==sample['inputs'] and row['seed']==sample['seed']
        assert row['plan']==sample['plan']
        for control in ('previous','signed'):
            for key,error in row['pairs'][control]['errors'].items():
                assert error['sha256']==sample['observations'][key]['sha256'], (row['seed'],key)


def emit(tables,archived,write,output):
    """Create fresh exports only after every supplied measurement has passed."""
    content={name+'.csv':cal.csv_bytes(rows) for name,rows in tables.items()}
    if archived:
        for name,data in content.items():
            path=HERE/name
            if write:
                path.write_bytes(data)
            assert data==path.read_bytes(),path
    if output:
        output.mkdir()
        for name,data in content.items():
            (output/name).write_bytes(data)
    for data in content.values():
        print(data.decode(),end='')


def check(event_path,counter_path,write=False,output=None):
    archived=not event_path and not counter_path
    e=json.loads((event_path or EVENTS).read_bytes())
    pairs=events(e,archived)
    tables={'cycle-pairs':pairs}
    if archived or counter_path:
        p=json.loads((counter_path or COUNTERS).read_bytes())
        assert all(p[key]==e[key] for key in ('device','driver','runtime','card','cupy','numpy'))
        match_outputs(e,p)
        if archived:
            assert p['device']=='NVIDIA RTX A6000' and e['end']<p['start']
        tables['cycle-transfer']=transfer(pairs,counters(p))
    emit(tables,archived,write,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--events',type=Path)
    parser.add_argument('--counters',type=Path)
    parser.add_argument('--output',type=Path,help='new directory for checked tables')
    parser.add_argument('--write',action='store_true')
    a=parser.parse_args()
    if not __debug__ or a.write and (a.events or a.counters):
        parser.error('Enable assertions and only regenerate tables from the archived run')
    check(a.events,a.counters,a.write,a.output)
