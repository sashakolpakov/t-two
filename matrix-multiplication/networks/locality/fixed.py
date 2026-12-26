"""Fixed-size two-method checks of the rescheduled D2 against three controls."""
from pathlib import Path
from hashlib import sha256
from statistics import median
from itertools import accumulate
import argparse
import json
import math
import re
import tiles
import pairs
import overlap
import weave

NATIVE="hs2"
TUNED="hs2-lt"
SERIAL="d2-serial"
NAMES=(NATIVE,TUNED,SERIAL)


def scale(n):
    """Use the archived graph at full or half side, with exact block addresses."""
    raw,plan,kernels,counts=tiles.read()
    if n==10240:
        return raw,plan,kernels,counts
    assert n==5120
    def divide(x):
        assert x%4==0
        return x//4
    for name,size in plan['buffers'].items():
        plan['buffers'][name]=divide(size)
    for name,steps in plan['methods'].items():
        for step in steps:
            if 'gemm' in step:
                batches,rows,k=step['gemm']
                step['gemm']=[batches,rows//2,k//2]
            else:
                step['threads']=divide(step['threads'])
                if 'params' in step:
                    step['params']=list(map(divide,step['params']))
        parts=raw[name+'.cu'].decode().split('extern "C" __global__ void ')
        side=512 if name=="d2" else 1280
        def change(body):
            tag=f"uint j=(i/{side})*10240+i%{side};"
            def address(m):
                pos=int(m[2])
                if m[1]=='j' and tag in body:
                    row,col=divmod(pos,10240)
                    assert row%side==col%side==0
                    offset=row//2*n+col//2
                else:
                    offset=divide(pos)
                return f'[{m[1]}+{offset}u]'
            new=re.sub(r'\[([ij])\+(\d+)u\]',address,body)
            return new.replace(tag,f"uint j=(i/{side//2})*5120+i%{side//2};")
        raw[name+'.cu']='extern "C" __global__ void '.join(map(change,parts)).encode()
    kernels={p.split('(')[0]:p.replace('uint j=(i/256)*5120+i%256;','uint j=(i/512)*10240+i%512;')
             for p in raw['d2.cu'].decode().split('extern "C" __global__ void ')[1:]}
    return raw,plan,kernels,counts


def set_size(n):
    tiles.K=n//20
    tiles.Q=tiles.K**2
    tiles.N=n
    if n==5120:
        original=tiles.packed
        def scaled_pack(*args):
            code=original(*args).replace('(i/512)*10240+i%512','(i/256)*5120+i%256')
            assert code.count('(i/256)*5120+i%256')==1
            return code
        tiles.packed=scaled_pack


def serial(cp,pool,raw,plan):
    # Make the same 119 calls, with workspace aliasing, as the frozen runner.
    mod=cp.RawModule(code=raw['d2.cu'].decode(),options=('--fmad=false',))
    queue=[]
    for op in plan['methods']['d2']:
        args=[pool[k] for k in op['buffers']]
        if 'gemm' in op:
            b,m,k=op['gemm']
            assert m==k
            x,y,z=[v[:b*k*k].reshape(b,k,k) for v in args]
            queue.append(lambda x=x,y=y,z=z:cp.matmul(x,y,out=z))
        else:
            assert not op.get('params')
            queue.append(tiles.task(mod.get_function(op['name']),op['threads']//128,128,tuple(args)))
    assert len(queue)==119
    return tiles.sequence(queue)


def records(raw,plan):
    pins=pairs.pins(raw)|weave.source_ids()
    pins[Path(__file__).name]=sha256(Path(__file__).read_bytes()).hexdigest()
    pins['launches']=sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    return pins


def run(n,path,controls):
    import timing
    from timing import cp
    from paired import LeafLibrary
    raw,plan,kernels,counts=scale(n)
    set_size(n)
    meta=timing.guard(24 if n==10240 else 10)
    pool,arrays,front,old,finish=tiles.setup(cp,raw,plan)
    native=serial(cp,pool,raw,plan)
    lib=LeafLibrary()
    algo=pairs.ALGO
    chunk=84
    runners=[]
    for control in controls:
        jobs,stages,close=pairs.make(cp,plan,raw,arrays,pool,front,old,finish,kernels,counts,
                                     'pack',64,chunk,[algo if control==TUNED else 'native',algo])
        if control==SERIAL:
            jobs['hs2']=native
        overlapped=overlap.plan(cp,lib,arrays,chunk,counts,old[2],2,True)
        stages={'front':stages['front'],'prepare':stages['prepare'],
                'multiply_and_recover':overlapped,'finish':stages['finish']}
        jobs['d2']=tiles.sequence(stages.values())
        # The common runner uses hs2 as the control key. Rename on disk.
        runners.append((control,jobs,stages,close))
    for control,jobs,stages,close in runners:
        cases=[]
        for seed in pairs.SEEDS:
            case=pairs.trial(cp,timing,arrays,jobs,stages,seed)
            saved=arrays[2].copy()
            arrays[2].fill(cp.nan)
            native()
            case["max_serial_difference"]=float(cp.max(cp.abs(saved-arrays[2])))
            assert math.isfinite(case["max_serial_difference"])
            for k in ("gpu_ms","wall_ms","errors","replay"):
                case[k]={"control":case[k]['hs2'],"candidate":case[k]['d2']}
            case["order"]=[['control' if s=='hs2' else 'candidate' for s in row] for row in case['order']]
            cases.append(case)
        data=dict(meta,n=n,control=control,sources=records(raw,plan),chunk=chunk,block=64,
                  candidate='D2, interleaved inputs and overlapped cuBLASLt FP32',
                  algorithm=algo,extra_bytes=sum(buf.nbytes for buf in arrays[-3:]),cases=cases)
        audit(data)
        with (path/f'{control}-{n}.json').open('x') as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write('\n')
        close()
    lib.close()


def audit(data):
    n=data['n']
    raw,plan,kernels,counts=scale(n)
    assert data['sources']==records(raw,plan) and not data['tf32']
    assert data['extra_bytes']==12*(n//20)**2*3990
    assert data['chunk']==84 and data['block']==64 and data['algorithm']==pairs.ALGO
    assert data['control'] in NAMES
    prior=json.loads((tiles.HERE.parent/'d2-pairs-10240-a6000.json').read_bytes())
    for seed,c,ref in zip(pairs.SEEDS,data['cases'],prior['cases'],strict=True):
        assert seed==c['seed'] and c['errors']==c['replay']
        assert c['order']==[['control' if s=='hs2' else 'candidate' for s in row] for row in pairs.orders(seed)]
        assert math.isfinite(c['max_serial_difference'])
        for e in c['errors'].values():
            assert 0<=e['relative']<2e-4 and math.isfinite(e['max_abs'])
        if n==10240:
            assert c['hashes']==ref['hashes']
            assert c['errors']['candidate']==ref['errors']['d2']
            assert c['errors']['control']==ref['errors']['d2' if data['control']==SERIAL else 'hs2']
            assert c['max_serial_difference']==0
    for clock in ('gpu_ms','wall_ms'):
        times=[[x for c in data['cases'] for x in c[clock][k]] for k in ('control','candidate')]
        assert all(len(t)==16 and all(0<x<math.inf for x in t) for t in times)
        saved=[100*(1-b/a) for a,b in zip(*times)]
        print(n,data['control'],clock,'control / candidate',list(map(median,times)),median(saved),sum(x>0 for x in saved))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    select=parser.add_mutually_exclusive_group(required=True)
    select.add_argument('--check',type=Path,nargs='+')
    select.add_argument('--output',type=Path)
    parser.add_argument('--size',type=int,choices=(5120,10240))
    parser.add_argument('--controls',choices=NAMES,nargs='+',default=list(NAMES))
    opts=parser.parse_args()
    if not __debug__ or (opts.output and (opts.output.exists() or not opts.size)):
        parser.error("enable assertions, choose a size and a new output directory")
    if opts.check:
        for path in opts.check:
            audit(json.loads(path.read_bytes()))
    else:
        opts.output.mkdir()
        run(opts.size,opts.output,opts.controls)
