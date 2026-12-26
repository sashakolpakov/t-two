"""Test plan rebinding, structural recovery and repeated use with fresh values."""
import argparse
import sys
from pathlib import Path
import json
import hashlib
import random
import execute

HERE=Path(__file__).resolve().parent
NET=HERE.parent
sys.path.insert(0,str(NET/'sparse'))
import bsr_cuda as bsr


def paths(seed):
    a,b,c,groups=bsr.geometry(16,seed)
    rng=random.Random(seed+332)
    rng.shuffle(a)
    rng.shuffle(b)
    return a,b,c


def masks():
    sys.path.insert(0,str(NET/'sparse/compact'))
    import cyclic
    for seed in range(200):
        a,b,c=paths(seed)
        dest,perm=execute.cycle_slots(a,b)
        assert c==dest and len(perm)==112
        i,j,k=perm[:32],perm[32:64],perm[64:]
        expected={(l,r,c.index((row,col))) for l,(row,h) in enumerate(a)
                  for r,(inner,col) in enumerate(b) if inner==h}
        found=set()
        outputs=set()
        for l,r,o,n,add in cyclic.CALLS:
            for d in range(n):
                block=k[o+d]
                assert bool(add)==(block in outputs)
                outputs.add(block)
                found.add((i[l+d],j[r+d],block))
        assert expected==found and len(found)==64
    for bad in (a[:-1],a[:-1]+[a[0]],[(i,(i+d)%16) for i in range(16) for d in (0,2)]):
        try:
            execute.cycle_slots(bad,b)
        except ValueError:
            pass
        else:
            raise AssertionError('accepted an invalid support')
    print('Verified 200 permuted supports and rejected invalid masks.')


def sources():
    names=['execute.py','exercise.py','fixed.py','tiles.py','overlap.py','pairs.py','weave.py',
           '../t-two-repro.pyz','../leaf_tune/paired.py','../leaf_tune/screen.py','../leaf_tune/sweep.py',
           '../sparse/bsr_cuda.py','../sparse/compact/cyclic.py','../sparse/compact/tuned.py',
           '../sparse/compact/transpose.py','../sparse/variants.py','../structured_cubes.py']
    return {name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in names}


def smoke():
    import cupy as cp
    rng=cp.random.RandomState(1325)
    def fill(x):
        for block in x if x.ndim==3 else cp.split(x,20):
            block[:]=rng.standard_normal(block.shape,dtype='f')
    def check(actual,reference):
        rel=float(cp.linalg.norm(reference-actual))/float(cp.linalg.norm(reference))
        assert 0<=rel<2e-4
        return rel
    result=dict(sources=sources(),driver=cp.cuda.runtime.driverGetVersion(),cupy=cp.__version__,
                device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),checks={})
    def dense(n):
        a,b,c=[cp.empty((n,n),'f') for _ in range(3)]
        with execute.dense(a,b,c) as run:
            errors=[]
            for _ in range(2):
                fill(a)
                fill(b)
                c.fill(cp.nan)
                run()
                errors.append(check(c,a.astype('d')@b.astype('d')))
            return errors
    def sparse(w):
        left,right,dest=paths(611)
        a,b,c=[cp.zeros((len(m),w,w),'f') for m in (left,right,dest)]
        with execute.sparse(a,b,c,left,right) as (run,outputs):
            assert dest==outputs
            errors=[]
            for _ in range(2):
                fill(a)
                fill(b)
                c.fill(cp.nan)
                run()
                worst=0.
                for blk,(i,j) in zip(c,outputs):
                    ref=sum(a[l].astype('d')@b[r].astype('d') for l,(ii,h) in enumerate(left)
                            for r,(hh,jj) in enumerate(right) if i==ii and h==hh and j==jj)
                    worst=max(worst,check(blk,ref))
                errors.append(worst)
            return errors
    for fn,size in [(dense,5120),(dense,10240),(sparse,1024),(sparse,2048)]:
        errors=fn(size)
        result['checks'][str(size)]=errors
        print(size,errors,flush=True)
        cp.get_default_memory_pool().free_all_blocks()
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--masks-only',action='store_true')
    args=parser.parse_args()
    if not __debug__ or (args.output and args.output.exists()):
        parser.error("enable assertions and choose an unused path")
    masks()
    if args.output:
        data=smoke()
        with args.output.open('x') as file:
            json.dump(data,file,indent=2,allow_nan=False)
            file.write('\n')
    elif not args.masks_only:
        data=json.loads((HERE/'exercise.json').read_bytes())
        assert data['sources']==sources() and set(data['checks'])=={'5120','10240','1024','2048'}
        for size,errors in data['checks'].items():
            assert len(errors)==2 and all(0<=e<2e-4 for e in errors)
            print(size,errors)
