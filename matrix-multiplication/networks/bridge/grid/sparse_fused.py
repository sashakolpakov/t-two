"""Pair W16 with fused X/Y joins against the original direct or signed control.

python -B sparse_fused.py --q 16 --control signed --output fused-16-signed.json
python -B sparse_fused.py --check fused-*.json --match --write fused.csv
python -B sparse_fused.py --self-test
"""
import argparse
import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
from time import perf_counter

import audit_grid as ag
import run
import sparse_join


def pins(control):
    paths = (Path(__file__).resolve(), Path(sparse_join.__file__).resolve())
    return ag.pins(control) | {str(p.relative_to(ag.HERE.parents[2])):
                               ag.schedule.digest(p.read_bytes()) for p in paths}


def verify(data, match=False, regenerate=False):
    q, control = data["q"], data["control"]
    assert data["source_sha256"] == pins(control)
    assert (q, data["t"], data["leaf"]) in ((1,16,4), (16,16,4))
    assert data["candidate"] == "weighted" and data["implementation"] == "fused_xy"
    assert data["seeds"] == list(ag.schedule.SEEDS) and data["rounds"] == 4
    assert data["maps"] == [data["counts"][k] for k in ("alpha","beta","gamma")]
    row = ag.verify(dict(data, source_sha256=ag.pins(control)), regenerate)
    if match:
        old = json.loads((ag.HERE/f"main-{q}-{control}.json").read_bytes())
        ag.verify(old)
        assert old["counts"] == data["counts"] and old["seeds"] == data["seeds"]
        for a,b in zip(old["cases"], data["cases"], strict=True):
            assert a["inputs"] == b["inputs"] and a["order"] == b["order"]
            for m in ("weighted",control):
                assert a["errors"][m]["sha256"] == b["errors"][m]["sha256"], (q,control,m,b["seed"])
    return row


def measure(q, control, path):
    import numpy as np
    import cupy as cp
    import stream
    assert os.environ["NVIDIA_TF32_OVERRIDE"] == os.environ["CUPY_TF32"] == "0"
    rt = cp.cuda.runtime
    handle = cp.cuda.device.get_cublas_handle()
    data = dict(source_sha256=pins(control), q=q, t=16, leaf=4, control=control,
                candidate="weighted", implementation="fused_xy", rounds=4,
                seeds=list(ag.schedule.SEEDS), counts=ag.counts(q,16,4),
                tolerance=ag.TOLERANCE, tf32=False,
                device=rt.getDeviceProperties(0)["name"].decode(), card=os.getenv("CUDA_VISIBLE_DEVICES"),
                driver=rt.driverGetVersion(), runtime=rt.runtimeGetVersion(), numpy=np.__version__,
                cupy=cp.__version__, cublas=cp.cuda.cublas.getVersion(handle),
                start=datetime.now(timezone.utc).isoformat(), cases=[])
    print(data["counts"], flush=True)
    data["host_peak_before_plan_bytes"] = run.peak_rss()
    start = perf_counter()
    plan = stream.plan(16)
    data["plan_ms"] = 1000*(perf_counter()-start)
    data["host_peak_after_plan_bytes"] = run.peak_rss()
    data["maps"] = list(map(int,plan["maps"]))
    assert plan["R"] == data["counts"]["weighted"]["gates_per_path"]
    assert data["maps"] == [data["counts"][k] for k in ("alpha","beta","gamma")]
    print(f"One host plan in {data['plan_ms']:.1f} ms", flush=True)
    for seed in data["seeds"]:
        data["cases"].append(run.case(cp,np,sparse_join,plan,data,seed))
        print(f"Completed seed {seed}", flush=True)
    data.update(end=datetime.now(timezone.utc).isoformat(), host_peak_bytes=run.peak_rss())
    data["summary"] = ag.summarize(data)
    verify(data)
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    print(data["summary"])


def self_test():
    """CPU emulation of the lane selectors and cyclic register sums on integer tiles."""
    import numpy as np
    lanes = np.arange(16)

    def dot(a,b):
        return sum(a[:,lanes//4*4+r] * b[:,r*4+lanes%4] for r in range(4))

    for q in (1,16):
        for seed in ag.schedule.SEEDS:
            left,right,dest,groups = ag.schedule.geometry(q,seed)
            table = sparse_join.tour(groups)
            rng = np.random.default_rng(seed)
            x,y = [rng.integers(-5,6,size=(len(blocks),5,16)) for blocks in (left,right)]
            expected = np.zeros((len(dest),5,4,4),dtype=int)
            for group in groups:
                for a,b,o in group:
                    expected[o] += x[a].reshape(-1,4,4) @ y[b].reshape(-1,4,4)
            actual = np.empty((len(dest),5,16),dtype=int)
            if q == 1:
                actual[0] = dot(x[0],y[0])
            else:
                for k,(a,b,c,d,o,s,t) in enumerate(table):
                    ac = dot(x[a],y[c])
                    actual[s] = dot(x[a],y[d])
                    actual[t] = dot(x[b],y[c])
                    if k:
                        actual[o] = carry + ac
                    else:
                        first = ac
                    carry = dot(x[b],y[d])
                actual[table[0][4]] = carry + first
            np.testing.assert_array_equal(actual.reshape(expected.shape),expected)
            print(f"q={q} seed={seed} verified {sum(map(len,groups))} paths and {actual.size} entries")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output",type=Path)
    action.add_argument("--check",nargs="+",type=Path)
    action.add_argument("--self-test",action="store_true")
    parser.add_argument("--q",type=int,choices=(1,16))
    parser.add_argument("--control",choices=("direct","signed"))
    parser.add_argument("--match",action="store_true",help="check input and full-output hashes against main runs")
    parser.add_argument("--inputs",action="store_true",help="regenerate NumPy input hashes")
    parser.add_argument("--write",type=Path,help="write CSV to a fresh path")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions")
    if (args.match or args.write or args.inputs) and not args.check:
        parser.error("--match, --inputs and --write require --check")
    if (args.q or args.control) and not args.output:
        parser.error("--q and --control require --output")
    if args.self_test:
        self_test()
    elif args.check:
        rows = [dict(source=f.name,**verify(json.loads(f.read_bytes()),args.match,args.inputs))
                for f in args.check]
        buf = io.StringIO()
        writer = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        if args.write:
            with args.write.open("x") as f:
                f.write(buf.getvalue())
        else:
            print(buf.getvalue(),end="")
    else:
        if not args.q or not args.control or args.output.exists() or not args.output.parent.is_dir():
            parser.error("Choose --q, --control and a fresh output path")
        measure(args.q,args.control,args.output)


if __name__ == "__main__":
    main()
