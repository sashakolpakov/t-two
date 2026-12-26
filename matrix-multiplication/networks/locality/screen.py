"""Test isolated D2 stages at one size before selecting the complete candidate."""
import os
os.environ.update(CUPY_TF32='0',NVIDIA_TF32_OVERRIDE='0')
import cupy as cp
from tiles import *
from statistics import median
import sys

def test(outfile):
    raw,plan,kernels,counts=read()
    props=cp.cuda.runtime.getDeviceProperties(0)
    print(props['name'],flush=True)
    pool,arrays,front,old,finish=setup(cp,raw,plan)
    a,b,c,p,x,y,z=arrays
    rng=cp.random.RandomState(10240)
    for d in (a,b):
        d[:]=rng.standard_normal(d.shape,dtype='f')
    sequence(front)()
    candidates={'original':sequence(old[0])}
    for mode,block in [('pack',128),('cache',512)]:
        f=build(cp,mode,0,arrays,kernels,counts,block)
        if mode=='pack':
            from inspect import getclosurevars
            h=getclosurevars(f).nonlocals
            for size in (32,64,128,256):
                if size<=h['fn'].max_threads_per_block:
                    candidates['pack'+str(size)]=task(h['fn'],Q*29//size,size,h['args'])
        else:
            candidates[mode]=f
    def bench(label,funcs,dest):
        ref=None
        errors={}
        for k,f in funcs.items():
            dest.fill(cp.nan)
            f()
            if ref is None:
                ref=dest.copy()
            if k=='sum':
                errors[k]=float(cp.max(cp.abs(dest-ref)))
                assert errors[k]<0.1
            else:
                assert bool(cp.array_equal(ref.view('u4'),dest.view('u4')))
                errors[k]=0
        samples={k:[] for k in funcs}
        for j in range(8):
            for k in (list(funcs) if j%2==0 else list(funcs)[::-1]):
                samples[k].append(measure(cp,funcs[k]))
        print(label, {k:round(median(t),3) for k,t in samples.items()},flush=True)
        return dict(ms=samples,max_abs=errors)
    results={'prepare_left':bench('prepare_left',candidates,x)}
    if '--sum' in sys.argv:
        sequence(old[1])()
        cp.matmul(x,y,out=z)
        results['recover']=bench('recover',{'original':sequence(old[2]),'sum':build(cp,'sum',0,arrays,kernels,counts,512)},p[:487*Q])
    with open(outfile,'x') as f:
        json.dump(results,f,indent=2)
if __name__=='__main__':
    test(sys.argv[1])
