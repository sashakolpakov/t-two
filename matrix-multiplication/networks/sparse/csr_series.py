"""Synchronized batches with changing FP32 values on fixed CSR supports.

Both variants start with resident matrices and two resident sets of values.
Each series using a plan pays to build it anew. Compilation and first library
use are warmed before comparison. A single reusable CSR result suffices.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import csr_reuse as reuse
from csr_reuse import control

HERE = Path(__file__).resolve().parent
LENGTHS = (1,12,32,64,256)
ORDERS = (("reuse","fresh"), ("fresh","reuse"))*3


def sources():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__),Path(reuse.__file__),Path(control.__file__))}


def test(cp, sparse, kernel, seed):
    variants = reuse.matrices(seed)
    refs = [control.reference(seed,*v) for v in variants]
    def upload(matrix):
        indices, values = matrix
        return sparse.csr_matrix((cp.asarray(values.ravel()), cp.asarray(indices.ravel()),
                                  cp.arange(0,indices.size+1,reuse.D,dtype="i4")),
                                 shape=(reuse.N,reuse.N))
    a,b = map(upload,variants[0])
    values = [(cp.asarray(x[1].ravel()),cp.asarray(y[1].ravel())) for x,y in variants]
    sync = cp.cuda.Stream.null.synchronize

    def series(label, count):
        sync()
        t0 = perf_counter()
        if label=="reuse":
            run, _, plan = reuse.setup(cp,sparse,kernel,a,b)
        else:
            plan = None
            def run():
                return a @ b
        for i in range(count):
            x,y = values[i%2]
            cp.copyto(a.data,x)
            cp.copyto(b.data,y)
            out = run()
            sync()
            if i+1 != count:
                del out
        ms = 1000*(perf_counter()-t0)
        return dict(total_ms=ms,setup_ms=plan["total"] if plan else None,
                    final=reuse.check(out,refs[(count-1)%2]))
    for name in ORDERS[0]:
        series(name,2)
    trials = []
    for n in LENGTHS:
        for order in ORDERS:
            trials.append(dict(count=n,order=list(order),methods={m:series(m,n) for m in order}))
    return dict(seed=seed,inputs=[r[0] for r in refs],trials=trials)


def run():
    os.environ.update(NVIDIA_TF32_OVERRIDE="0", CUPY_TF32="0")
    import cupy as cp
    from cupyx.scipy import sparse
    sync = cp.cuda.Stream.null.synchronize
    sync()
    t0 = perf_counter()
    kernel = cp.RawKernel(reuse.KERNEL,"numeric")
    kernel.compile()
    sync()
    compile_ms = 1e3*(perf_counter()-t0)
    return dict(sources=sources(),device=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),cupy=cp.__version__,numpy=np.__version__,
                driver=cp.cuda.runtime.driverGetVersion(),runtime=cp.cuda.runtime.runtimeGetVersion(),
                compile_or_load_ms=compile_ms,cases=[test(cp,sparse,kernel,s) for s in control.SEEDS])


def audit(data):
    assert data["sources"]==sources()
    assert 0 < data["compile_or_load_ms"] < math.inf
    print("seed   calls   setup_ms   reuse_including_setup_ms   fresh_ms   saved_pct   wins")
    for seed,case in zip(control.SEEDS,data["cases"],strict=True):
        assert case["seed"]==seed
        expected = [control.reference(seed,*v)[0] for v in reuse.matrices(seed)]
        assert case["inputs"]==expected
        assert [(row["count"],tuple(row["order"])) for row in case["trials"]] == [
            (n,order) for n in LENGTHS for order in ORDERS]
        for n in LENGTHS:
            rows = [r["methods"] for r in case["trials"] if r["count"]==n]
            for row in rows:
                for name in ("fresh","reuse"):
                    check = row[name]["final"]
                    assert check["support_matches"] and check["checked_entries"]==expected[0]["output_nnz"]
                    assert 0<=check["relative_frobenius"]<=1e-5 and 0<=check["max_entry_relative"]<=1e-5
                    assert 0 < row[name]["total_ms"] < math.inf
                assert 0 < row["reuse"]["setup_ms"] <= row["reuse"]["total_ms"]
                assert row["fresh"]["setup_ms"] is None
            times = [median(row[name]["total_ms"] for row in rows) for name in ("reuse","fresh")]
            saves = [100*(1-row["reuse"]["total_ms"]/row["fresh"]["total_ms"]) for row in rows]
            print(seed,n,round(median(row["reuse"]["setup_ms"] for row in rows),3),
                  *(round(t,3) for t in times),round(median(saves),2),sum(t>0 for t in saves))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if not __debug__ or (args.output and args.output.exists()):
        parser.error("enable assertions and use a fresh output path")
    data = run() if args.output else json.loads((HERE/"csr-series.json").read_bytes())
    audit(data)
    if args.output:
        with args.output.open("x") as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write("\n")
