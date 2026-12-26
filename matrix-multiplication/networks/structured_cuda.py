"""Time the same four block circuits as structured_metal.py on a single CUDA device."""
import argparse
from datetime import datetime, timezone
from itertools import product
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.update(NVIDIA_TF32_OVERRIDE="0", CUPY_TF32="0")
import numpy as np
import structured_metal as sm

HERE = Path(__file__).resolve().parent
SEEDS = (29511, 29513)
WIDTHS = (64, 128, 512, 1024)
MASKS = ((3, False), (3, True), (4, False), (4, True), (3, None))


def sources():
    files = (Path(__file__), HERE / "structured_metal.py", HERE / "structured_cubes.py",
             HERE / "order_three_cubature.py", HERE.parent / "check.py", HERE / "timing.py")
    return {f.name: sm.digest(f.read_bytes()) for f in files}


def circuits(q, k, upper):
    if upper is None:
        tetra, bilr = sm.dense_circuits()
        specs = {"tetrahedron": tetra, "bilr": bilr}
    else:
        paths = [({(i,h):1}, {(h,j):1}, {(i,j):1}) for i,h,j in sorted(sm.support(q,upper))]
        specs = {"structured": list(sm.gates(q,upper)), "masked_classical": paths}
    specs["dense_strassen"] = list(sm.gates(2))
    for label, gates in specs.items():
        side = 2 if label == "dense_strassen" else q
        leaf = q*k//side
        scales = [1.]+[.5]*24 if label == "tetrahedron" else None
        paths = (sm.support(side,dense_left=True) if upper is None or side == 2
                 else sm.support(side,upper))
        sm.check_gates(gates,scales,paths)
        yield label, len(gates), leaf, kernel(sm.transforms(gates,side,leaf),side,leaf,scales)


def kernel(maps, q, k, scales):
    # The same signed, one-based addresses as Metal. One thread per written element.
    tables = []
    for name, rows in zip(("left", "right", "dest"), maps, strict=True):
        offsets, values = [0], []
        for row in rows:
            values.extend(row)
            offsets.append(len(values))
        for suffix, data in (("ptr",offsets),("entry",values)):
            tables.append(f"__constant__ int {name}_{suffix}[] = {{{','.join(map(str,data))}}};")
    scale = ""
    if scales:
        scale = " * (gate == 0 ? 1.0f : 0.5f)"
    return "\n".join(tables) + f"""
constexpr int N = {q*k}, K = {k}, Q = {q}, area = K*K;
__device__ float form(const float *a, int pos, const int *ptr, const int *entry, int gate) {{
    float v = 0;
    for (int i = ptr[gate]; i < ptr[gate+1]; ++i) {{
        int e = entry[i];
        float t = a[pos + abs(e)-1];
        v += e > 0 ? t : -t;
    }}
    return v{scale};
}}
extern "C" __global__ void pack(const float *a, const float *b, float *x, float *y) {{
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    int gate = idx/area, loc = idx%area, pos = loc/K*N + loc%K;
    x[idx] = form(a, pos, left_ptr, left_entry, gate);
    y[idx] = form(b, pos, right_ptr, right_entry, gate);
}}
extern "C" __global__ void unpack(const float *z, float *c) {{
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    int row = idx/N, col = idx%N, block = row/K*Q + col/K, pos = row%K*K + col%K;
    float v = 0;
    for (int i = dest_ptr[block]; i < dest_ptr[block+1]; ++i) {{
        int e = dest_entry[i], gate = abs(e)-1;
        float t = z[gate*area+pos]{scale};
        v += e > 0 ? t : -t;
    }}
    c[idx] = v;
}}
"""


def inputs(q, k, upper, seed):
    rng = np.random.default_rng(seed)
    a,b = [rng.standard_normal((q*k,q*k),dtype=np.float32) for _ in range(2)]
    for i,j in product(range(q), repeat=2):
        block = np.s_[i*k:(i+1)*k,j*k:(j+1)*k]
        if upper is not None and abs(i-j)>1:
            a[block] = 0
        if upper and i>j:
            b[block] = 0
    return a,b


def runner(cp, a, b, out, scratch, count, k, code):
    module = cp.RawModule(code=code, options=("--fmad=false",))
    pack, unpack = (module.get_function(fn) for fn in ("pack","unpack"))
    length = count*k*k
    if length%256 or out.size%256:
        raise ValueError("Grid requires a multiple of 256")
    x,y,z = [buf[:length].reshape(count,k,k) for buf in scratch]
    def run():
        pack((length//256,), (256,), (a,b,x,y))
        cp.matmul(x,y,out=z)
        unpack((out.size//256,), (256,), (z,out))
    return run


def measure(cp, timing, q, k, upper, seed):
    host = inputs(q,k,upper,seed)
    hashes = {name:sm.digest(mat) for name,mat in zip("ab",host)}
    a,b = map(cp.asarray,host)
    del host
    ref = timing.reference(a,b)
    norm = float(cp.linalg.norm(ref))
    out = cp.empty_like(a)
    plans = list(circuits(q,k,upper))
    scratch = [cp.empty(max(r*s*s for _,r,s,_ in plans),dtype="f") for _ in range(3)]
    methods = {label:runner(cp,a,b,out,scratch,r,s,code) for label,r,s,code in plans}
    methods["dense_cublas"] = lambda: cp.matmul(a,b,out=out)
    order = sm.paired_order(seed,2,methods)
    def validate(run):
        out.fill(cp.nan)
        run()
        err = timing.check(out,ref,norm)
        if err["relative"] > sm.TOLERANCE:
            raise ArithmeticError(err)
        return dict(relative_frobenius=err["relative"], max_absolute=err["max_abs"])
    errors = {}
    for label in sorted(methods):
        errors[label] = validate(methods[label])
        methods[label]()
    start,end = cp.cuda.Event(),cp.cuda.Event()
    cp.cuda.Stream.null.synchronize()
    gpu,wall = ({m:[] for m in methods} for _ in range(2))
    for row in order:
        for label in row:
            t = perf_counter()
            start.record()
            methods[label]()
            end.record()
            end.synchronize()
            wall[label].append((perf_counter()-t)*1000)
            gpu[label].append(cp.cuda.get_elapsed_time(start,end))
    for label,run in methods.items():
        if validate(run) != errors[label]:
            raise ArithmeticError("Nonreproducible error for "+label)
    raw = dict(samples_ms=gpu,submit_ms=wall,order=order,warmups=2)
    compared = ("structured",) if upper is not None else ("tetrahedron","bilr")
    return dict(outer=q,tile=k,upper=upper,order=q*k,seed=seed,input_sha256=hashes,
                maps={name:dict(block_products=r,tile=s,cu_sha256=sm.digest(src.encode()))
                      for name,r,s,src in plans},gpu_error=errors,gpu_raw=raw,
                paired=sm.paired_stats(raw,methods,compared,order))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--tiles",type=int,nargs="+",choices=WIDTHS,default=WIDTHS)
    args = parser.parse_args()
    if args.output.exists() or len(set(args.tiles)) != len(args.tiles):
        parser.error("choose unique tile sizes and a new output path")
    import timing
    import cupy as cp
    report = dict(started_utc=datetime.now(timezone.utc).isoformat(),source_sha256=sources(),
                  cycles=2,relative_error_limit=sm.TOLERANCE,environment=timing.guard(4),cases=[])
    for k,(q,upper),seed in product(args.tiles,MASKS,SEEDS):
        case = measure(cp,timing,q,k,upper,seed)
        report["cases"].append(case)
        print(k,q,upper,seed,case["paired"]["samples_ms"],flush=True)
        cp.get_default_memory_pool().free_all_blocks()
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    with args.output.open("x") as handle:
        json.dump(report,handle,allow_nan=False,indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
