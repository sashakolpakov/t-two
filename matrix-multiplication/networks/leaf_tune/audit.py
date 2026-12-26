"""Check the order-10,240 FP32 leaf diagnostics without CUDA or NumPy."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
BASELINE = json.loads((HERE.parent/"crossover/d2-pairs-10240-a6000.json").read_text())
TAG = "20/24/26/0/0"


def digest(stem):
    return sha256((HERE/f"{stem}.py").read_bytes()).hexdigest()


def load(folder,stem):
    data = json.loads((folder/f"{stem}.json").read_text())
    meta = data if stem=="paired" else data['meta']
    assert meta['sha256']==BASELINE['sources']
    assert meta['tf32'] is False and meta['device']=="NVIDIA RTX A6000"
    assert meta['free_start'] >= (meta['limit_gib']+3)*2**30
    for dep in ('screen','sweep','paired'):
        assert meta[f'{dep}_sha256']==digest(dep)
        if dep==stem:
            break
    if stem!="paired":
        assert data['seed']==20261222 and data['hashes']==BASELINE['cases'][0]['hashes']
    return data


def samples(row,n):
    values = row['gpu_ms']
    assert all(len(series)==n and all(0<v<1e5 for v in series) for series in values.values())
    assert row['median_ms']=={tag:median(series) for tag,series in values.items()}
    if 'order' in row:
        assert len(row['order'])==n and all(sorted(order)==sorted(values) for order in row['order'])


def heuristics(data):
    expected = {'d2':{144:10,136:15,120:2,130:1,140:1}, 'hs2':{49:14}}
    for method,shapes in expected.items():
        rows = data['results'][method]
        assert {r['shape'][0]:r['occurrences'] for r in rows}==shapes
        for row in rows:
            samples(row,9)
            assert set(row['gpu_ms'])==set(row['relative_to_native'])=={'native',*row['lt_descriptors']}
            assert all(0<=v<1e-5 for v in row['relative_to_native'].values())


def sweep(data):
    for method,sizes,m,k in [('d2',[136,144,3990],512,512),('hs2',[49,686],640,1280)]:
        for row,b in zip(data['results'][method],sizes,strict=True):
            assert row['shape']==[b,m,k] and row['full_batch']==sizes[-1]
            assert [(r['mode'],r['pad']) for r in row['results']]==[
                ('NN',0),('NT',0),('TN',0),('NN',16),('NN',32)]
            for trial in row['results']:
                initial,final = trial['screen'],trial['final']
                samples(initial,2)
                samples(final,7)
                control = 'native-contiguous'
                algorithms = [tag for tag in initial['median_ms'] if tag!=control]
                top = sorted(algorithms,key=initial['median_ms'].get)[:3]
                assert set(final['median_ms'])==set(trial['relative_to_native'])=={control,*top}
                assert all(0<=v<1e-5 for v in trial['relative_to_native'].values())
                if not trial['pad'] and trial['mode'] in ('NN','TN'):
                    med = final['median_ms']
                    value = f"{med[TAG]:.4f} ms" if TAG in med else "outside shortlist"
                    print(method,b,trial['mode'],f"contiguous CuPy {med[control]:.4f} ms, Lt {TAG} {value}")


def paired(data):
    assert data['algorithm']==TAG and data['n']==10240
    assert data['limit_gib']==9 and data['relative_error_limit']==2e-4
    for row,ref in zip(data['cases'],BASELINE['cases'],strict=True):
        assert all(row[key]==ref[key] for key in ('seed','hashes','order','warmups'))
        assert row['replay']==row['errors'] and 0<row['pool_bytes']<=9*2**30
        for method in ('d2','hs2'):
            error = row['errors'][method]
            assert 0<=error['relative']<2e-4 and isfinite(error['max_abs'])
            for clock in ('gpu_ms','wall_ms'):
                samples = row[clock][method]
                assert len(samples)==8 and all(0<v<1e5 for v in samples)
    for clock in ('gpu_ms','wall_ms'):
        d2,hs2 = ([v for row in data['cases'] for v in row[clock][m]] for m in ('d2','hs2'))
        savings = [100*(1-d/h) for d,h in zip(d2,hs2,strict=True)]
        print(clock,f"D2 {median(d2):.3f}, HS2 {median(hs2):.3f}, paired D2 saving {median(savings):+.2f}%, "
              f"{sum(v>0 for v in savings)}/16 wins")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=HERE)
    parser.add_argument('--leaves-only',action='store_true')
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    heuristics(load(args.folder,'screen'))
    sweep(load(args.folder,'sweep'))
    if not args.leaves_only:
        paired(load(args.folder,'paired'))
