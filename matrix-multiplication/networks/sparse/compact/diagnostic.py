"""Isolate library call costs for choosing leaf layouts. No product claims."""
from pathlib import Path
import sys, json
from statistics import median
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import bsr_cuda
import numpy as np
import cupy as cp
from cupy.cuda import cublas as bl


def time(f):
    e,g=cp.cuda.Event(),cp.cuda.Event()
    f()
    vals=[]
    for _ in range(4):
        e.record()
        f()
        g.record()
        g.synchronize()
        vals.append(cp.cuda.get_elapsed_time(e,g))
    return round(median(vals),4)


def trial(w,k,batch):
    handle=cp.cuda.device.get_cublas_handle()
    a,b,c=(cp.random.uniform(size=(batch,*shape),dtype='f') for shape in ((w,k),(k,w),(w,w)))
    def ptr(arr):
        return cp.arange(batch,dtype='Q')*arr.strides[0]+arr.data.ptr
    x,y,z=map(ptr,(a,b,c))
    one,zero=np.array(1,'f'),np.array(0,'f')
    p,q=(r.ctypes.data for r in (one,zero))
    row=dict(w=w,k=k,batch=batch)
    for ta,tb in ((0,0),(1,0),(0,1),(1,1)):
        lb,la=(k if tb else w),(w if ta else k)
        label=f"{tb}{ta}"
        row[label+" ptr"]=time(lambda:bl.sgemmBatched(handle,tb,ta,w,w,k,p,y.data.ptr,lb,x.data.ptr,la,q,z.data.ptr,w,batch))
        row[label+" strided"]=time(lambda:bl.sgemmStridedBatched(handle,tb,ta,w,w,k,p,b.data.ptr,lb,w*k,a.data.ptr,la,w*k,q,c.data.ptr,w,w*w,batch))
        if not ta and not tb:
            for algo in (-1,0,1,2,4,7,10,16,23):
                try:
                    row["ex"+str(algo)]=time(lambda:bl.gemmBatchedEx(handle,0,0,w,w,k,p,y.data.ptr,0,lb,x.data.ptr,0,la,q,z.data.ptr,0,w,batch,bl.CUBLAS_COMPUTE_32F,algo))
                except bl.CUBLASError:
                    continue
    return row


if __name__=="__main__":
    for k in [512,1024]:
        for shape in ((2*k,2*k,64),(k,k,448),(2*k,k,112)):
            print(json.dumps(trial(*shape)),flush=True)
            cp.get_default_memory_pool().free_all_blocks()
