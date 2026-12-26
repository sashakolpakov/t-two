"""Separate event profile of the fixed-support block-sparse comparison.

Use the stored seed and match the archived input bytes. Validate the
instrumented outputs against one another. The original scripts perform
the separate FP64 checks. Pass --output FILE to run, or no args to audit.
"""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median

import bsr_cuda as bsr

HERE = Path(__file__).resolve().parent
CASES = ((16, 256), (16, 1024), (16, 2048), (24, 2048))
SEED = 20261222


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def original(q, k):
    filename = "bsr-a6000.json" if q == 16 else "sparser-q24.json"
    data = json.loads((HERE/filename).read_bytes())
    assert data["sha256"] == file_digest(HERE/"bsr_cuda.py")
    return next(case for case in data["cases"]
                if (case["q"], case["k"], case["seed"]) == (q,k,SEED))


def measure(cp, q, k):
    import numpy as np
    record = original(q,k)
    bill = bsr.counts(q,k)
    needed = bill["stored_bytes"] + bill["signed_workspace_bytes"] + 48*q*k*k + 4*bsr.GIB
    if cp.cuda.runtime.memGetInfo()[0] < needed:
        raise MemoryError(f"Need {needed/bsr.GIB:.2f} GiB free")
    left, right, dest, groups = bsr.geometry(q, SEED)
    rng = cp.random.RandomState(SEED)
    a,b = (rng.standard_normal((len(keys),2*k,2*k), dtype='f') for keys in (left,right))
    inputs = [bsr.digest(a),bsr.digest(b)]
    assert inputs == record["inputs"]
    c = cp.empty((len(dest),2*k,2*k),dtype='f')
    x,y,z = (cp.empty((len(keys),7,k,k),dtype='f') for keys in (left,right,dest))
    direct = bsr.pointers(cp,(a,b,c),groups,2*k,1)
    batch = bsr.pointers(cp,(x,y,z),groups,k,7)
    mod = cp.RawModule(code=bsr.KERNEL)
    pre,post = (mod.get_function(n) for n in ("prepare","recover"))
    kk = np.int32(k)
    def prepare():
        pre((k*k//256,len(left)),(256,),(a,b,x,y,kk))
    def recover():
        post((k*k//256,len(dest)),(256,),(z,c,kk))
    def check():
        direct()
        ref = c.copy()
        c.fill(cp.nan)
        prepare()
        batch()
        recover()
        err2 = norm2 = 0.
        for a0,b0 in zip(ref,c,strict=True):
            a64 = a0.astype('d')
            norm2 += float(cp.linalg.norm(a64.ravel()))**2
            err2 += float(cp.linalg.norm((a64-b0).ravel()))**2
        return (err2/norm2)**0.5

    rel = check()
    direct()
    prepare()
    batch()
    recover()
    cp.cuda.Stream.null.synchronize()
    # Events are created before timing. No synchronization inside a method.
    stamps = [cp.cuda.Event() for _ in range(4)]
    for stamp in stamps:
        stamp.record()
    stamps[-1].synchronize()
    order = bsr.orders(SEED)
    rows = []
    for pair in order:
        values = {}
        for method in pair:
            steps = (("direct",direct),) if method=="direct" else (
                ("prepare",prepare),("multiply",batch),("recover",recover))
            stamps[0].record()
            for event, (_,run) in zip(stamps[1:],steps):
                run()
                event.record()
            stamps[len(steps)].synchronize()
            for idx, (label,_) in enumerate(steps):
                values[label] = cp.cuda.get_elapsed_time(stamps[idx],stamps[idx+1])
            if method=="signed":
                values["complete"] = cp.cuda.get_elapsed_time(stamps[0],stamps[3])
        rows.append(values)
    replay = check()
    return dict(q=q,k=k,inputs=inputs,seed=SEED,order=order,rows_ms=rows,
                relative_to_fp32_direct=rel,replay=replay)


def report(data):
    assert data["source"] == file_digest(Path(__file__))
    assert data["benchmark"] == file_digest(HERE/"bsr_cuda.py")
    print("Order  block  direct  prepare  multiply  recover  maps  product-saving  net-saving  wins")
    for case,(q,k) in zip(data["cases"],CASES,strict=True):
        assert (case["q"],case["k"],case["seed"]) == (q,k,SEED)
        ref = original(q,k)
        assert case["inputs"]==ref["inputs"] and case["order"]==ref["order"]
        assert 0 <= case["relative_to_fp32_direct"] == case["replay"] < 2e-4
        rows = case["rows_ms"]
        assert len(rows)==8
        for row in rows:
            assert all(0 < v < math.inf for v in row.values())
            stages = row["prepare"]+row["multiply"]+row["recover"]
            assert math.isclose(stages,row["complete"],rel_tol=1e-5,abs_tol=1e-4)
        medians = [median(v[label] for v in rows) for label in
                   ("direct","prepare","multiply","recover")]
        maps = median(v["prepare"]+v["recover"] for v in rows)
        products = median(v["direct"]-v["multiply"] for v in rows)
        net = [v["direct"]-v["complete"] for v in rows]
        print(2*q*k,2*k,*[round(v,3) for v in (*medians,maps,products,median(net))],
              sum(t>0 for t in net),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    if not __debug__ or (args.output and args.output.exists()):
        parser.error("enable assertions and choose a new path")
    if args.output:
        import cupy as cp
        dev = cp.cuda.runtime
        data = dict(source=file_digest(Path(__file__)),benchmark=file_digest(HERE/"bsr_cuda.py"),
                    card=os.environ.get("CUDA_VISIBLE_DEVICES"),tf32=False,cupy=cp.__version__,
                    gpu=dev.getDeviceProperties(0)["name"].decode(),driver=dev.driverGetVersion(),
                    runtime=dev.runtimeGetVersion(),cases=[])
        for q,k in CASES:
            data["cases"].append(measure(cp,q,k))
            cp.get_default_memory_pool().free_all_blocks()
            print("Profiled",q,k,flush=True)
        report(data)
        with args.output.open('x') as out:
            json.dump(data,out,indent=2,allow_nan=False)
            out.write("\n")
    else:
        report(json.loads((HERE/"bsr-stages.json").read_bytes()))


if __name__=="__main__":
    main()
