"""Check the cache-tiled W16 cycle and test the original held-order model."""
import argparse
from math import isfinite
from pathlib import Path
import json
from statistics import median

import check_cycle as reference
import tiled_cycle as trial

HERE=trial.HERE
EVENTS=HERE/'tiled-events.json'
COUNTERS=HERE/'tiled-counters.json'

# Source row counts in the first three of the four remaining digit passes.
# A private value loses one store and one read. The old final layout also
# required a read and a write for each tile. Shared values remain in memory.
PIVOTS=51128
PRIVATE=312248+293888+278528-PIVOTS
SAVED=2*(PRIVATE+512**2)*48*16*4
# Digests independently reconstructed by test_locality.py in the checkout.
TABLES=('07ed3ff7d0c2db6fe78198e42228f5c14de7beadd376045c2a630e30a354ee16',
        'f5f3f2dc440bbdf392fe90f2924058f9e2973c04b977b17a4e3059374c3e71f3',
        'e63186407fa1a4ada32e7a65d2c551683e9f132a7aac0b9ddae28f24dee6d114',
        '8bba5a833cf2072b05b9e3a9be82be4d80d2652d9b9ddbcf20af8dbacac01674')


def logical():
    bills=reference.logical()
    prior=bills['weighted']
    assert SAVED==6731857920
    return dict(previous=prior,weighted=dict(ops=prior['ops'],bytes=prior['bytes']-SAVED),
                signed=bills['signed'])


def verify(d,profile):
    reference.common(d,profile,pins=trial.pins,projection_key='projection')
    for row in d['cases']:
        info=row['plan']
        a,b,c=(info[k] for k in ('inputs','products','outputs'))
        old=row['projection']['wires']
        assert a['slots']==old['slots'] and a['calls']==24
        assert (a['run'],a['tile'],a['left'],a['streaming'])==(8,6,True,False)
        assert a['extra_allocated_bytes']==old['extra_allocated_bytes']+3420712
        assert b['batch']==81 and b['batches']==1296 and b['live']==101885
        assert b['shared']==70848 and b['threads']==576 and b['extra_allocated_bytes']==4*18**4
        assert (c['order'],c['lanes'],c['width'],c['threads'])==('local',16,16,128)
        assert c['rows']==857206 and c['terms']==11453836
        assert c['calls']==7 and c['extra_allocated_bytes']==60417648
        assert info['launches']==a['calls']+b['batches']+c['calls']
        assert a['extra_numerical_bytes']==c['extra_numerical_bytes']==0
        assert info['extra_table_bytes']==sum(x['extra_allocated_bytes'] for x in (a,b,c))
        tail=c['terminal']
        assert (tail['pivots'],tail['logical_bytes_eliminated'])==(PIVOTS,SAVED)
        assert tuple(x['table_sha256'] for x in (a,b,c,tail))==TABLES
        if not profile:
            times=row['stages_ms']
            assert set(times)=={'previous','weighted'}
            for runs in times.values():
                assert len(runs)==2
                assert all(len(x)==3 and all(isfinite(t) and t>0 for t in x) for x in runs)


def events(data,archived=True):
    return reference.events(data,archived,verify=verify)


def stages(d):
    out=[]
    for method in ('previous','weighted'):
        runs=[values for r in d['cases'] for values in r['stages_ms'][method]]
        a,b,c=(median(col) for col in zip(*runs,strict=True))
        out.append(dict(method=method,rounds=len(runs),inputs_ms=a,products_and_projection_ms=b,
                        recovery_ms=c,total_ms=median(map(sum,runs))))
    return out


def check(event_path,counter_path,write=False,output=None):
    archived=not event_path and not counter_path
    data=json.loads((event_path or EVENTS).read_bytes())
    pairs=events(data,archived)
    tables={'tiled-pairs':pairs,'tiled-stages':stages(data)}
    if archived or counter_path:
        profile=json.loads((counter_path or COUNTERS).read_bytes())
        for key in ('device','driver','runtime','card','cupy','numpy'):
            assert data[key]==profile[key]
        reference.match_outputs(data,profile)
        for r,s in zip(data['cases'],profile['cases'],strict=True):
            assert r['projection']==s['projection']
        assert data['end']<profile['start']
        if archived:
            assert profile['device']=='NVIDIA RTX A6000'
        vol=reference.counters(profile,verify=verify)
        tables['tiled-transfer']=reference.transfer(pairs,vol,bills=logical)
    reference.emit(tables,archived,write,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--events',type=Path)
    parser.add_argument('--counters',type=Path)
    parser.add_argument('--output',type=Path,help='new directory for checked tables')
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    if not __debug__ or args.write and (args.events or args.counters):
        parser.error('Enable assertions and only write CSV from archived runs')
    check(args.events,args.counters,args.write,args.output)
