"""Screen FP32 cuBLASLt algorithms on the first actual product of each leaf shape."""
import argparse
import ctypes as C
import inspect
import json
import os
from pathlib import Path
from statistics import median
import sys

os.environ.update(NVIDIA_TF32_OVERRIDE="0", CUPY_TF32="0")
import cupy as cp
import numpy as np


class Heuristic(C.Structure):
    # cublasLtMatmulHeuristicResult_t, CUDA 12.9.
    _fields_ = [("algo", C.c_uint64*8), ("workspace", C.c_size_t),
                ("status", C.c_int), ("waves", C.c_float), ("reserved", C.c_int*4)]


ptr = C.c_void_p
ref = C.byref
lt = C.CDLL('libcublasLt.so.12')


def call(name, *args):
    status = getattr(lt,'cublasLt'+name)(*args)
    if status:
        raise RuntimeError(name, status)


def layout(rows, cols, batch):
    desc = ptr()
    call("MatrixLayoutCreate", ref(desc), 0, C.c_uint64(rows),
         C.c_uint64(cols), C.c_int64(rows))  # CUDA_R_32F, column major
    for key,value in [(5, C.c_int(batch)), (6, C.c_int64(rows*cols))]:
        call("MatrixLayoutSetAttribute", desc, key, ref(value), C.c_size_t(C.sizeof(value)))
    return desc


class Choices:
    def __init__(self, handle, batch, m, k):
        self.handle = handle
        self.op, self.preference = ptr(),ptr()
        call("MatmulDescCreate", ref(self.op), 68, 0)  # CUBLAS_COMPUTE_32F, CUDA_R_32F
        self.left, self.right, self.dest = (layout(k,col,batch) for col in (k,m,m))
        call("MatmulPreferenceCreate", ref(self.preference))  # no extra workspace
        count = C.c_int()
        self.options = (Heuristic*32)()
        call("MatmulAlgoGetHeuristic", handle, self.op, self.left, self.right,
             self.dest, self.dest, self.preference, len(self.options),
             self.options, ref(count))
        self.ids = [i for i in range(count.value)
                    if not self.options[i].status and not self.options[i].workspace]

    def bind(self, i, x, y, z):
        # Row-major C = X @ Y as C^T = Y^T @ X^T in column-major storage.
        args = (self.handle, self.op, ref(C.c_float(1)), ptr(y.data.ptr), self.left,
                ptr(x.data.ptr), self.right, ref(C.c_float(0)), ptr(z.data.ptr),
                self.dest, ptr(z.data.ptr), self.dest, ref(self.options[i].algo),
                ptr(), C.c_size_t(0), ptr())
        return lambda: call("Matmul", *args)

    def close(self):
        for layout_desc in self.left, self.right, self.dest:
            call("MatrixLayoutDestroy", layout_desc)
        call("MatmulPreferenceDestroy", self.preference)
        call("MatmulDescDestroy", self.op)


def sample(handle, x, y, z):
    cfg = Choices(handle, *x.shape)
    methods = {"native": lambda: cp.matmul(x,y,out=z)}
    methods.update({str(i): cfg.bind(i,x,y,z) for i in cfg.ids})
    methods["native"]()
    expected = z.copy()
    errors = {}
    for tag, trial in methods.items():
        z.fill(cp.nan)
        trial()
        err = float(cp.linalg.norm(expected-z))/float(cp.linalg.norm(expected))
        if not err < 1e-5:
            raise ArithmeticError(tag, err)
        errors[tag] = err
    times = {tag: [] for tag in methods}
    rng = np.random.default_rng(1)
    begin,end = cp.cuda.Event(), cp.cuda.Event()
    for _ in range(9):
        for tag in rng.permutation(list(methods)):
            begin.record()
            methods[tag]()
            end.record()
            end.synchronize()
            times[tag].append(cp.cuda.get_elapsed_time(begin,end))
    med = {k:median(v) for k,v in times.items()}
    print(x.shape, {k:round(v,4) for k,v in med.items()}, flush=True)
    encodings = {str(i):list(cfg.options[i].algo) for i in cfg.ids}
    cfg.close()
    return dict(shape=list(x.shape),gpu_ms=times, median_ms=med,relative_to_native=errors,
                lt_descriptors=encodings)


def load():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--networks", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    sys.path[:0] = [str(args.plan.resolve()),str(args.networks.resolve())]
    os.chdir(args.plan)
    import timing
    import cuda_trials
    meta = timing.guard(15)
    meta['sha256'] = {file:timing.digest(file) for file in ['plan.json','d2.cu','hs2.cu','cuda_trials.py']}
    meta['screen_sha256'] = timing.digest(__file__)
    plan = json.loads(Path('plan.json').read_text())
    pool = {key:cp.empty(size//4,dtype='f4') for key,size in plan['buffers'].items()}
    a,b,out = [pool[k].reshape(10240,10240) for k in ('a','b','out')]
    tasks = {}
    for name in ('hs2','d2'):
        run = cuda_trials.build(name,plan['methods'][name],pool)
        tasks[name] = inspect.getclosurevars(run).nonlocals['tasks']
    return output, meta, tasks, a,b,out


def main():
    output, meta, tasks, a,b,out = load()
    import timing
    seed = 20261222
    hashes = timing.generate(a,b,seed,"normal")
    handle = ptr()
    call('Create',ref(handle))
    results = {}
    for method, commands in tasks.items():
        shapes = {}
        for fn,args,kwargs in commands:
            if fn is cp.matmul:
                key = str(args[0].shape)
                if key not in shapes:
                    shapes[key] = sample(handle,*args,kwargs['out'])
                    shapes[key]['occurrences'] = 0
                shapes[key]['occurrences'] += 1
            fn(*args,**kwargs)
        results[method] = list(shapes.values())
    call('Destroy',handle)
    output.write_text(json.dumps(dict(meta=meta,seed=seed,hashes=hashes,
                                      results=results), indent=2,allow_nan=False)+'\n')


if __name__ == "__main__":
    main()
