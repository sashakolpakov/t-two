"""Local audit, including all published GPU samples. No CUDA installation required."""
from collections import Counter, defaultdict
from contextlib import chdir
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import argparse
import json
import os
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
for key in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def exports():
    from cuda_schedule import export
    from cuda_scale import scale
    from shutil import copy
    with TemporaryDirectory() as d, chdir(d):
        work=Path(d)
        export(work)
        copy(ROOT/'cuda_trials.py',work)
        out={}
        for n in [10240,20480,30720]:
            if n>10240:
                scale(n)
            path=work if n==10240 else work/str(n)
            out[n]={name:digest(path/name) for name in ('cuda_trials.py','plan.json','d2.cu','hs2.cu')}
    return out


def audit():
    expected=exports()
    cases=defaultdict(list)
    groups=defaultdict(list)
    ids=defaultdict(list)
    for file in sorted((HERE/'results').glob('*.json')):
        d=json.loads(file.read_text())
        name=file.stem.split('-')[0]
        n=d['n']
        kind=d['kind']
        ids[name].append(d['seed'])
        assert d['device']=='NVIDIA RTX A6000' and d['tf32'] is False
        assert d['common']==digest(HERE/'timing.py')
        assert 0<d['pool_bytes']<=d['limit_gib']*2**30<=d['free_start']-3*2**30
        assert all(len(bytes.fromhex(d['hashes'][x]))==32 for x in ('a','b'))
        assert d['norm']>0 and isfinite(d['norm'])
        files={'six':['six.cu','six_gpu.py'],'large':['mean.cu','fused.cu','large.py'],
               'mean':['mean.cu','mean_gpu.py'],'protect':['protect.cu','fused.cu','protect.py'],
               'control':['protect.cu','control.cu','control.py'],
               'signs':['protect.cu','signs.cu','signs.py']}[name]
        source={nm:digest(HERE/nm) for nm in files}
        if name=='six':
            import heavy
            t=d['t']
            assert n==2*t*t*d['k']
            assert d['points']==sum(c*(t-1)**i for i,c in enumerate((16,168,372,312,114,18,1)))
            assert {k:list(v) for k,v in heavy.triplet(t)}==d['weights']
            keys={'cublas','strassen1',*d['weights']}
            key=(name,n,kind,t)
        else:
            source.update(expected[n])
            keys={'cublas','hs2','d2'}
            keys.update({'mean':['H0.0625x2s0','H0.0625x2s0.125'],
                         'large':['split','fused'],'protect':['fused','balanced','signed'],
                         'control':['scaled_d2','scaled_hs2'],
                         'signs':['signed_d2','signed_hs2','signed_change']}[name])
            if name=='large':
                assert d['errors']['fused']==d['errors']['split']
            if name in ('protect','signs'):
                assert d['sign_seed']==d['seed']+537
            key=(name,n,kind,0)
        assert d['sources']==source,(file.name,d['sources'],source)
        assert keys==set(d['errors'])==set(d['gpu_ms'])==set(d['wall_ms'])
        rounds=len(d['order'])
        assert rounds and rounds%len(keys)==0
        for row in d['order']:
            assert set(row)==keys and len(row)==len(keys)
        for col in zip(*d['order']):
            assert Counter(col)==Counter({k:rounds//len(keys) for k in keys})
        for k in keys:
            assert all(isfinite(x) and x>=0 for x in d['errors'][k].values())
            for metric in ['gpu_ms','wall_ms']:
                v=d[metric][k]
                assert len(v)==rounds and all(isfinite(x) and x>0 for x in v)
        if kind=='integer':
            assert all(v['relative']==0 for k,v in d['errors'].items() if k!='positive' or t==3)
        cases[n,kind,d['seed']].append(d)
        groups[key].append(d)
    for matches in cases.values():
        first=matches[0]
        for other in matches[1:]:
            assert first['hashes']==other['hashes']
            for name in first['errors'].keys() & other['errors'].keys():
                assert first['errors'][name]==other['errors'][name]
        if any('signed_change' in d['errors'] for d in matches):
            change=next(d['errors']['signed_change'] for d in matches if 'signed_change' in d['errors'])
            protect=next(d['errors']['signed'] for d in matches if 'signed' in d['errors'])
            assert change==protect
    assert {k:sorted(v) for k,v in ids.items()}=={
        'large':[94701,94702,94703,95101,95102], 'mean':list(range(94701,94707)),
        'six':list(range(5301,5316)), 'protect':[94704,94705,94706,94707,94708,96441,96442,96443],
        'control':[94705,96441], 'signs':[94706,96443]}
    assert len(cases)==28
    assert sum(len(d['order']) for group in groups.values() for d in group)==220
    assert sum(len(d['order'])*len(d['errors']) for group in groups.values() for d in group)==1250
    print('Verified 38 A6000 records, 28 input pairs, 220 rounds and 1250 timed products.')
    return groups


def summary(groups):
    for key,runs in sorted(groups.items()):
        name,n,kind,t=key
        target={'six':'root','mean':'H0.0625x2s0.125','large':'fused','protect':'signed','control':'scaled_d2','signs':'signed_change'}[name]
        print(name,n,kind,t,'inputs',len(runs),'rounds',sum(len(d['order']) for d in runs))
        if name == 'large':
            for control in ('hs2', 'cublas'):
                savings = [100 * (1 - x/y) for run in runs for x, y in
                           zip(run['gpu_ms']['d2'], run['gpu_ms'][control], strict=True)]
                wins = sum(s > 0 for s in savings)
                print(f"  unmodified D2 vs {control}: {wins}/{len(savings)} wins,"
                      f" median {median(savings):+.2f}%")
            for run in runs:
                times_gpu = run['gpu_ms']
                for control in ('hs2', 'd2'):
                    savings = [100 * (1 - x/y) for x, y in
                               zip(times_gpu['fused'], times_gpu[control], strict=True)]
                    wins = sum(s > 0 for s in savings)
                    print(f"  seed {run['seed']} fused vs {control}: {wins}/{len(savings)} wins,"
                          f" median {median(savings):+.2f}%, range {min(savings):+.2f} to {max(savings):+.2f}%")
        for k in sorted(runs[0]['errors']):
            def times(metric,method):
                return [x for d in runs for x in d[metric][method]]
            def saved(metric):
                return median(100*(1-a/b) for a,b in zip(times(metric,target),times(metric,k),strict=True))
            err=median(d['errors'][k]['relative'] for d in runs)
            ratio=median(d['errors'][target]['relative']/d['errors'][k]['relative']
                         for d in runs) if err else 0
            print(f"  {k:16} err {err:.6e} ratio {ratio:.5f} ms {median(times('gpu_ms',k)):.3f}"
                  f" gpu% {saved('gpu_ms'):.3f} wall% {saved('wall_ms'):.3f}")


def math_checks():
    from cycle_bound import verify_tensor
    verify_tensor()
    print('verified six-label tensor')
    for prog,record in (('continuum','continuum.json'),('channels','channels.json'),
                        ('response','response.json'),
                        ('passive','passive.json'),
                        ('gauge_search','gauge-results.json'),('heavy','heavy.json'),
                        ('routed','routed.json'),('asymptotic','asymptotic.json'),
                        ('compare','compare.json'),('independent','independent.txt'),
                        ('independent_centers','independent-centers.txt'),('mean_search','mean-search.json')):
        got=subprocess.check_output([sys.executable,'-B',str(HERE/(prog+'.py'))],cwd=HERE)
        assert got==(HERE/record).read_bytes(),record
        print('verified',record,flush=True)
    for program in ('order_three_cubature.py', 'two-orbit-residuals.py',
                    'order_three_dictionary.py', 'order_three_power.py',
                    'structured_cubes.py', 'measurement_inverse.py'):
        subprocess.run([sys.executable, '-B', '-S', str(HERE / program)], check=True)
    import explore
    html=explore.PAGE.replace('DATA_TOKEN',json.dumps(explore.curves(),separators=(',',':'),allow_nan=False))
    assert (HERE/'explore.html').read_text()==html
    print('verified explore.html')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions must be enabled')
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=('math','gpu','all'),default='all')
    mode=p.parse_args().mode
    if mode!='gpu':
        math_checks()
    if mode!='math':
        summary(audit())
