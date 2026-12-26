"""Audit the dense order sweep and matched fusion pairs, including all raw trials."""
import argparse
import csv
import io
from hashlib import sha256
import json
from pathlib import Path
import sys

import higher_audit as audit
import shared_pair
import sparse_fused

HERE=Path(__file__).resolve().parent
PLANS=('higher','pairedfusion')
# Fingerprint of the sorted per-array hashes built with the archived NumPy.
BANK={16:'7fe1a473e0d8d2bc87cf1d07ef7530015b0b09a77bd47b899eb97cfe5efcb8be',
      32:'3c4e9d8312cbd844d397a60dafdd797c784c971a779b713f5761f0347cee9b36'}
FUSED=['fused-%d-%s.json'%(q,m) for q in (1,16) for m in ('direct','signed')]+['both-1.json','both-16.json']


def check(folder,orders,include_sparse,inputs=False):
    records=[]
    streams={}
    plans={}
    results={}
    for name in [f'{v}-{n}.json' for n in orders for v in PLANS]+(FUSED if include_sparse else []):
        data=json.loads((folder/name).read_bytes())
        n=data['counts']['n']
        q=data['q']
        signed=data['control']=='signed'
        if name in FUSED:
            if name.startswith('both-'):
                assert name==f'both-{q}.json'
                row=shared_pair.verify(data,match=True)
            else:
                assert name==f"fused-{q}-{data['control']}.json"
                row=sparse_fused.verify(data,match=True,regenerate=inputs)
            assert data['counts']['weighted']['ops']==audit.selected.shared(q,2048)[0]['ops']
            kernel='joins'
        else:
            variant=data['variant']
            assert variant in PLANS and name==f'{variant}-{n}.json'
            assert data['source_sha256'].keys() == (audit.selected.pins().keys() |
                    audit.EXTRAS | {'signed_fused.py','higher_audit.py'})
            row=audit.verify(data,n,inputs=inputs)
            if n in audit.PRIOR and variant=='higher':
                prior=json.loads((HERE/audit.PRIOR[n]).read_bytes())
                assert prior['counts']==data['counts']
                for old,new in zip(prior['cases'],data['cases'],strict=True):
                    assert old['inputs']==new['inputs'] and old['order']==new['order']
                    assert old['errors']['signed']['sha256']==new['errors']['signed']['sha256']
                    # Banding is a distinct FP32 evaluation of the same maps.
                    # Its output must repeat across both new controls below.
            table=data['bank_sha256']
            assert sha256(json.dumps(table,sort_keys=True).encode()).hexdigest()==BANK[data['t']]
            assert plans.setdefault(data['t'],table)==table
            kernel='bands'
        assert data['device']=='NVIDIA RTX A6000'
        for trial in data['cases']:
            key=n,q,trial['seed']
            assert streams.setdefault(key,trial['inputs'])==trial['inputs']
            for method in ['weighted',data['control']]:
                digest=trial['errors'][method]['sha256']
                code=kernel if method=='weighted' else method
                if method=='signed' and name.startswith(('pairedfusion','both-')):
                    code='signed-fused'
                assert results.setdefault((key,code),digest)==digest
        records.append(dict(source=name,**row))
    assert records
    text=io.StringIO()
    out=csv.DictWriter(text,fieldnames=records[0],lineterminator='\n')
    out.writeheader()
    out.writerows(records)
    return text.getvalue()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=HERE)
    p.add_argument('--orders',nargs='*',type=int,default=list(audit.ORDERS))
    p.add_argument('--dense-only',action='store_true')
    p.add_argument('--inputs',action='store_true')
    args=p.parse_args()
    if not __debug__ or len(set(args.orders))!=len(args.orders):
        p.error('Enable assertions. Use each order once.')
    sys.stdout.write(check(args.folder,args.orders,not args.dense_only,args.inputs))
