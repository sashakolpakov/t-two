"""Check saved timings, GPU inputs, arithmetic layouts and the complete comparison table."""
import argparse
import csv
from io import StringIO
import json
from pathlib import Path
import math
from statistics import median
import re

import fixed
import pairs
import tiles
import weave

ROOT=Path(__file__).resolve().parent

def load(name):
    return json.loads((ROOT/name).read_bytes())


def check_half():
    raw,plan,kernels,counts=tiles.read()
    half,sub,_,_=fixed.scale(5120)
    assert counts==[144]*10+[136]*15+[120]*2+[130,140]
    # Compare all launch dimensions, packed addresses and strided block coordinates.
    for name,side in [('d2',512),('hs2',1280)]:
        for a,b in zip(plan['methods'][name],sub['methods'][name],strict=True):
            assert a['buffers']==b['buffers'] and a['name']==b['name']
            if 'gemm' in a:
                t,m,k=a['gemm']
                assert b['gemm']==[t,m//2,k//2]
            else:
                assert a['threads']==4*b['threads'] and b['threads']%128==0
                assert a.get('params',[])==[4*x for x in b.get('params',[])]
        def canonical(code,n,k):
            result=[]
            for piece in code.decode().split('extern "C" __global__ void '):
                strided='uint j=(i/' in piece
                def address(match):
                    base,offset=match[1],int(match[2])
                    if base=='j' and strided:
                        r,c=divmod(offset,n)
                        assert r%k==c%k==0
                        return f'[{base}+tile({r//k},{c//k})]'
                    assert (2*offset)%(k*k)==0
                    return f'[{base}+half({2*offset//(k*k)})]'
                text=re.sub(r'\[([ij])\+(\d+)u\]',address,piece)
                result.append(text.replace(f'(i/{k})*{n}+i%{k}','(i/K)*N+i%K'))
            return result
        assert canonical(raw[name+'.cu'],10240,side)==canonical(half[name+'.cu'],5120,side//2)


def rows():
    check_half()
    for path in ('native.json','lt.json','weave.json'):
        obj=load(path)
        if path=='weave.json':
            assert obj['weave']==weave.source_ids() and obj['chunk']==84 and obj['streams']==2
            assert all(c['identical_to_serial'] for c in obj['cases'])
        pairs.audit(obj)
    for path,key,count in [('overlap.json','ms',4),('conveyor.json','ms',5)]:
        record=load(path)
        assert record['exact'] and record['seed']==10240
        assert all(len(samples)==count and all(0<v<math.inf for v in samples) for samples in record[key].values())
    for name in ('input.json','stages.json'):
        check=load(name)
        assert all(v==0 for v in check['prepare_left']['max_abs'].values())
        for result in check.values():
            assert all(len(v)==8 and all(0<t<math.inf for t in v) for v in result['ms'].values())
    small=load('small.json')
    assert small['exact'] and small['seed']==5120 and all(e==0 for e in small['errors'].values())
    for k,repeats in [('ms',7),('gemm_only',5)]:
        assert small[k] and all(len(t)==repeats and all(0<x<math.inf for x in t)
                                for t in small[k].values())
    for n in (5120,10240):
        seen={}
        for control in fixed.NAMES:
            file=f"{'main' if n==10240 else 'half'}/{control}-{n}.json"
            trial=load(file)
            fixed.audit(trial)
            assert trial['n']==n and trial['control']==control
            cases=trial['cases']
            for c in cases:
                digests=tuple(c['hashes'].values())
                assert len(set(digests))==2
                assert digests==seen.setdefault(c['seed'],digests)
                assert c['max_serial_difference']==0
                assert len(c['stages'])==5 and all(0<t<math.inf for s in c['stages'] for t in s.values())
            result=dict(order=n,control=control,record=file,extra_bytes=trial['extra_bytes'],
                        max_serial_difference=max(c['max_serial_difference'] for c in cases))
            for method in ('control','candidate'):
                result[method+'_error']=max(c['errors'][method]['relative'] for c in cases)
            for name in ('gpu','wall'):
                k=name+'_ms'
                def values(m):
                    assert all(len(c[k][m])==8 for c in cases)
                    return [x for c in cases for x in c[k][m]]
                a,b=map(values,('control','candidate'))
                saved=[100*(1-x/y) for x,y in zip(b,a,strict=True)]
                for label,val in [('control_ms',median(a)),('candidate_ms',median(b)),
                                  ('paired_pct',median(saved)),('wins',sum(z>0 for z in saved)),
                                  ('first_pct',median(saved[:8])),('second_pct',median(saved[8:]))]:
                    result[f'{name}_{label}']=round(val,5)
            yield result
        assert len(set(seen.values()))==2


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    records=list(rows())
    buffer=StringIO()
    writer=csv.DictWriter(buffer,fieldnames=list(records[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
    target=ROOT/'summary.csv'
    if args.write:
        target.write_bytes(buffer.getvalue().encode())
    assert buffer.getvalue().encode()==target.read_bytes()
