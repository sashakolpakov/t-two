"""Paired compact block-sparse products. Run with CuPy or audit with Python alone."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

os.environ.update(NVIDIA_TF32_OVERRIDE="0", CUPY_TF32="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
HERE = Path(__file__).resolve().parent
METHODS = ("direct", "signed")
SEEDS = (20261222, 20261223)
GIB = 1 << 30

# Row-major quadrants. Each input transformation is reused on every incident path.
KERNEL = r"""
extern "C" __global__ void prepare(const float* a, const float* b, float* x, float* y, int k) {
    const long long area = k*k;
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    const int j = i/k*(2*k)+i%k;
    const long long offset = blockIdx.y*4*area+j;
    const long long gate = blockIdx.y*7*area+i;
    const int low = 2*k*k;
    float u=a[offset], v=a[offset+k], w=a[offset+low], z=a[offset+low+k];
    x[gate]=u+z; x[gate+area]=w+z; x[gate+2*area]=u; x[gate+3*area]=z;
    x[gate+4*area]=u+v; x[gate+5*area]=w-u; x[gate+6*area]=v-z;
    u=b[offset]; v=b[offset+k]; w=b[offset+low]; z=b[offset+low+k];
    y[gate]=u+z; y[gate+area]=u; y[gate+2*area]=v-z; y[gate+3*area]=w-u;
    y[gate+4*area]=z; y[gate+5*area]=u+v; y[gate+6*area]=w+z;
}
extern "C" __global__ void recover(const float* z, float* c, int k) {
    const long long area = k*k;
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    const int j = i/k*(2*k)+i%k;
    const long long offset = blockIdx.y*4*area+j;
    const long long gate = blockIdx.y*7*area+i;
    const int low = 2*k*k;
    float a=z[gate],b=z[gate+area],d=z[gate+2*area],e=z[gate+3*area];
    float f=z[gate+4*area],g=z[gate+5*area],h=z[gate+6*area];
    c[offset]=a+e-f+h; c[offset+k]=d+f;
    c[offset+low]=b+e; c[offset+low+k]=a-b+d+g;
}
"""


def geometry(q, seed):
    rng = Random(seed)
    row, inner, col = (rng.sample(range(q), q) for _ in range(3))
    def edges(left, right):
        return sorted((left[i], right[(i+d) % q]) for i in range(q) for d in (0, 1))
    a, b = edges(row, inner), edges(inner, col)
    right = defaultdict(list)
    for slot, (h, j) in enumerate(b):
        right[h].append((j, slot))
    contributions = defaultdict(list)
    for slot, (i, h) in enumerate(a):
        for j, other in right[h]:
            contributions[i, j].append((slot, other))
    c = sorted(contributions)
    groups = [[(*contributions[ij][t], out) for out, ij in enumerate(c)
               if len(contributions[ij]) > t] for t in range(max(map(len, contributions.values())))]
    assert list(map(len, (a, b, c))) == [2*q, 2*q, 3*q]
    assert list(map(len, groups)) == [3*q, q]
    assert all(a[l][1] == b[r][0] and c[o] == (a[l][0], b[r][1])
               for group in groups for l, r, o in group)
    return a, b, c, groups


def counts(q, k):
    t, d, a, b = 4*q, 3*q, 2*q, 2*q
    direct = (16*t*k - 4*d)*k*k
    signed = (14*t*k + 5*(a+b) + d)*k*k
    assert direct-signed == k*k*(2*t*k-5*(a+b+d))
    return dict(order=2*k*q, block_side=2*k, active_a=a, active_b=b, active_c=d,
                paths=t, direct_ops=direct, signed_ops=signed, ops_saved_pct=100*(1-signed/direct),
                stored_bytes=4*(a+b+d)*(2*k)**2, signed_workspace_bytes=28*(a+b+d)*k*k)


def orders(seed):
    rng = Random(seed)
    result = []
    for _ in range(4):
        names = list(METHODS)
        rng.shuffle(names)
        result.extend([names, names[::-1]])
    return result


def digest(x):
    h = hashlib.sha256()
    for tile in x:
        h.update(tile.get())
    return h.hexdigest()


def pointers(cp, arrays, groups, width, gates):
    # One pointer array per operand per reduction pass. Each output appears at
    # most once in each pass. beta=1 only after its first contributing path.
    import numpy as np
    from cupy.cuda import cublas
    handle = cp.cuda.device.get_cublas_handle()
    one, zero = np.array(1, 'f'), np.array(0, 'f')
    steps = []
    for t, group in enumerate(groups):
        def vector(x, axis):
            return cp.asarray([x.data.ptr+(path[axis]*gates+v)*width*width*4
                               for path in group for v in range(gates)], dtype=cp.uint64)
        left, right, out = (vector(x, i) for i, x in enumerate(arrays))
        steps.append((right, left, out, one if t else zero, len(group)*gates))

    def launch():
        # cuBLAS interprets row-major operands as transposes.
        for b, a, c, beta, count in steps:
            cublas.sgemmBatched(handle, 0, 0, width, width, width, one.ctypes.data,
                                b.data.ptr, width, a.data.ptr, width, beta.ctypes.data,
                                c.data.ptr, width, count)
    return launch


def reference(cp, a, b, c, groups):
    ref = cp.empty(c.shape, dtype=cp.float64)
    for t, group in enumerate(groups):
        for l, r, o in group:
            product = a[l].astype('d') @ b[r].astype('d')
            if t:
                ref[o] += product
            else:
                ref[o] = product
    return ref, float(cp.linalg.norm(ref.ravel()))


def error(cp, c, ref, norm):
    err2, peak = 0., 0.
    for i in range(len(c)):
        diff = c[i] - ref[i]
        err2 += float(cp.linalg.norm(diff.ravel()))**2
        peak = max(peak, float(cp.max(cp.abs(diff))))
    assert math.isfinite(err2) and err2**.5 < 2e-4 * norm
    return [err2**.5/norm, peak]


def measure(cp, q, k, seed):
    import numpy as np
    meta = counts(q, k)
    required = (meta['stored_bytes']+meta['signed_workspace_bytes']+
                3*q*8*(2*k)**2 + 6*GIB)
    if cp.cuda.runtime.memGetInfo()[0] < required:
        raise MemoryError(f"Need {required/GIB:.2f} GiB free")
    t0 = perf_counter()
    left, right, dest, groups = geometry(q, seed)
    planning_ms = 1000*(perf_counter()-t0)
    rng = cp.random.RandomState(seed)
    a, b = (rng.standard_normal((len(keys), 2*k, 2*k), dtype='f') for keys in (left, right))
    c = cp.empty((len(dest), 2*k, 2*k), dtype='f')
    x, y, z = (cp.empty((len(keys), 7, k, k), dtype='f') for keys in (left, right, dest))
    inputs = [digest(a), digest(b)]
    direct = pointers(cp, (a,b,c), groups, 2*k, 1)
    batch = pointers(cp, (x,y,z), groups, k, 7)
    mod = cp.RawModule(code=KERNEL)
    prepare, recover = (mod.get_function(label) for label in ("prepare", "recover"))
    kk = np.int32(k)
    def signed():
        prepare((k*k//256,len(left)), (256,), (a,b,x,y,kk))
        batch()
        recover((k*k//256,len(dest)), (256,), (z,c,kk))

    methods = dict(direct=direct, signed=signed)
    ref, norm = reference(cp,a,b,c,groups)
    stream = cp.cuda.Stream.null
    def validate():
        errors = {}
        for label, run in methods.items():
            c.fill(cp.nan)
            run()
            errors[label] = error(cp,c,ref,norm)
        return errors
    errors = validate()
    for method in methods.values():
        method()
    stream.synchronize()
    begin, end = cp.cuda.Event(), cp.cuda.Event()
    gpu, wall = ({name:[] for name in METHODS} for _ in range(2))
    order = orders(seed)
    for names in order:
        for name in names:
            t = perf_counter()
            begin.record()
            methods[name]()
            end.record()
            end.synchronize()
            wall[name].append(1000*(perf_counter()-t))
            gpu[name].append(cp.cuda.get_elapsed_time(begin, end))
    replay = validate()
    assert errors == replay
    return dict(q=q,k=k,seed=seed,counts=meta,inputs=inputs,order=order,symbolic_ms=planning_ms,
                errors=errors,replay=replay,checked_entries=int(c.size),warmups=2,gpu_ms=gpu,wall_ms=wall)


def report(rows):
    for q, k in sorted(set((r["q"], r["k"]) for r in rows)):
        block = [r for r in rows if r["q"] == q and r["k"] == k]
        stats = counts(q,k)
        for r in block:
            assert r["order"] == orders(r["seed"]) and r["counts"] == stats
            assert r["checked_entries"] == 12*q*k*k and r["warmups"] == 2
            assert r["errors"] == r["replay"] and all(0 <= v[0] < 2e-4 for v in r["errors"].values())
        print(f"q={q}, k={k}, n={2*q*k}, arithmetic saving {stats['ops_saved_pct']:.2f}%")
        for clock in ("gpu_ms","wall_ms"):
            d,s = ([v for r in block for v in r[clock][m]] for m in METHODS)
            assert len(d) == len(s) == 8*len(block) and all(0 < v < math.inf for v in d+s)
            saves = [100*(1-y/x) for x,y in zip(d,s)]
            print(f"  {clock} direct {median(d):.3f} signed {median(s):.3f}, "
                  f"{median(saves):+.2f}%, {sum(t>0 for t in saves)}/{len(d)} wins",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--audit",type=Path,default=HERE/"bsr-a6000.json")
    parser.add_argument("--q",type=int,default=16)
    parser.add_argument("--widths",nargs="+",type=int,default=[256,1024,2048])
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    args=parser.parse_args()
    if not __debug__ or not 4 <= args.q <= 4096 or any(k<16 or k%16 or k>4096 for k in args.widths):
        parser.error("enable assertions, q in 4..4096 and k a multiple of 16 through 4096")
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.output:
        if args.output.exists():
            parser.error("use a fresh output file")
        import cupy as cp
        import numpy as np
        runtime=cp.cuda.runtime
        data=dict(sha256=sha,device=runtime.getDeviceProperties(0)['name'].decode(),driver=runtime.driverGetVersion(),
                  runtime=runtime.runtimeGetVersion(),cupy=cp.__version__,numpy=np.__version__,
                  cublas=cp.cuda.cublas.getVersion(cp.cuda.device.get_cublas_handle()),
                  card=os.environ.get("CUDA_VISIBLE_DEVICES"),tf32=False,cases=[])
        for k in args.widths:
            for seed in args.seeds:
                case=measure(cp,args.q,k,seed)
                data["cases"].append(case)
                report([case])
                cp.get_default_memory_pool().free_all_blocks()
        with args.output.open("x") as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write("\n")
    else:
        data=json.loads(args.audit.read_text())
    assert sha == data["sha256"] and not data["tf32"]
    assert [(r['q'],r['k'],r['seed']) for r in data['cases']] == [
        (args.q,k,seed) for k in args.widths for seed in args.seeds]
    report(data["cases"])


if __name__ == "__main__":
    main()
