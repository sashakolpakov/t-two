"""Audit the dedicated masked two-method trials and rebuild masked-pairs.csv."""
import argparse
from collections import Counter
from io import StringIO
from math import isfinite
import csv
import json
from pathlib import Path
from statistics import median

import hexagon_masks_cuda as bench
import masked_pairs_cuda as run

HERE = Path(__file__).resolve().parent
TABLE = HERE/"masked-pairs.csv"
CUDA = HERE/"masked-pairs-cuda"
METAL = HERE/"hexagon-masks"


def read(path):
    return json.loads(path.read_bytes())


def cuda_audit(n,mask,seed,control,record,sources,plan_bytes):
    assert (record["device"],record["tf32"])==("NVIDIA RTX A6000",False)
    assert (record["gpu"],record["cupy"],record["numpy"])==("1","14.3.0","2.4.4")
    assert record["limit_gib"]=={10240:9,20480:24}[n]
    assert (record["mask"],record["seed"],record["n"],record["control"])==(mask,seed,n,control)
    assert record["sources"] == bench.pins(n,mask) and record["original"]==sources
    assert record["runner"]==bench.digest(Path(run.__file__).read_bytes())
    assert 0 < plan_bytes == record["plan_bytes"] <= record["pool_bytes"] <= record["limit_gib"]*2**30
    assert record["limit_gib"]*2**30 <= record["free_start"]-3*2**30
    assert record["errors"]==record["replay"]
    assert isfinite(record["norm"]) and record["norm"]>0
    for e in record["errors"].values():
        assert isfinite(e["max_abs"]) and 0<=e["max_abs"]
    assert set(record["hashes"]) == {"a","b"}
    for h in record["hashes"].values():
        assert len(bytes.fromhex(h))==32


def summarize(device,n,mask,control,records):
    import rank_duel
    apple = device=="M5"
    fields = ["samples_ms","submit_ms"] if apple else ["gpu_ms","wall_ms"]
    error = "relative_frobenius" if apple else "relative"
    methods = (control,"structured")
    for seed,d in zip(bench.SEEDS,records,strict=True):
        assert d["seed"]==seed
        assert d["order"] == run.orders(methods,seed) == rank_duel.orders(methods,seed,4)
        assert Counter(map(tuple,d["order"]))=={methods:4,methods[::-1]:4}
        assert set(d["errors"])==set(methods)
        for name in methods:
            assert 0<=d["errors"][name][error]<2e-4
            for field in fields:
                assert set(d[field])==set(methods)
                times = d[field][name]
                assert len(times)==8 and all(isfinite(t) and t>0 for t in times)
    for group in [[r] for r in records]+[records]:
        row = dict(device=device,order=n,right=mask,control=control,
                   seed=group[0]["seed"] if len(group)==1 else "pooled",rounds=len(group)*8)
        for clock,field in zip(("gpu","wall"),fields):
            x,y = ([v for d in group for v in d[field][m]] for m in ("structured",control))
            row[clock+"_packed_ms"] = round(median(x),6)
            row[clock+"_control_ms"] = round(median(y),6)
            row[clock+"_saved_pct"] = round(100*median(1-a/b for a,b in zip(x,y)),6)
            row[clock+"_wins"] = sum(a<b for a,b in zip(x,y))
        row["packed_error"] = max(d["errors"]["structured"][error] for d in group)
        row["control_error"] = max(d["errors"][control][error] for d in group)
        yield row


def check_inputs(directory):
    """Regenerate the x86 NumPy stream on the host used for CUDA."""
    from hashlib import sha256
    seen = {}
    for n in bench.ORDERS:
        for mask in bench.MASKS:
            for seed in bench.SEEDS:
                hashes = {key:sha256() for key in "ab"}
                for key,_,panel in bench.generate(n,mask,seed):
                    hashes[key].update(panel)
                actual = {key:h.hexdigest() for key,h in hashes.items()}
                assert seen.setdefault((n,seed),actual["a"])==actual["a"]
                for control in ("hs2","masked_classical"):
                    path = directory/f"{n}-{mask}-{seed}-{control}.json"
                    record = read(path)
                    if record["hashes"] != actual:
                        raise ValueError(f"{path} input mismatch. Check the NumPy version and architecture.")
                print(n,mask,seed,"verified both inputs against both runs",flush=True)


def audit():
    import live_cuda
    files = live_cuda.export_checkout()
    pinned = live_cuda.verify_sources(files)
    outputs = {}
    for device,n in (("M5",10240),("A6000",10240),("A6000",20480)):
        size = sum(json.loads(files[f"{n}/plan.json"])["buffers"].values())
        for mask in bench.MASKS:
            controls = ("hs2","masked_classical")
            for control in controls:
                records = []
                for seed in bench.SEEDS:
                    if device=="M5":
                        folder = METAL if control=="hs2" else HERE/"hexagon-paths"
                        d = read(folder/f"m5-{n}-{mask}-{seed}.json")
                        check = d["inputs"],d["errors"]["structured"]["sha256"]
                        assert outputs.setdefault((device,n,mask,seed),check)==check
                        assert (d["device"],d["cohort"],d["n"]) == ("Apple M5",mask,n)
                        assert sum(d["buffer_bytes"].values())==size and d["warmups"]==1
                        assert not d["metal_fast_math"] and not d["mps_allow_reduced_precision"]
                        assert all(e["passed"] and e["entries"]==n*n and
                                   e["sha256"]==d["warmup_hashes"][name] for name,e in d["errors"].items())
                    else:
                        d = read(CUDA/f"{n}-{mask}-{seed}-{control}.json")
                        cuda_audit(n,mask,seed,control,d,pinned[n],size)
                        key = n,mask,seed
                        check = d["hashes"],d["errors"]["structured"],d["norm"]
                        assert outputs.setdefault(key,check)==check
                        if n==10240 and seed==bench.SEEDS[0]:
                            prior = read(HERE/"hexagon-masks-cuda"/f"{n}-{mask}-{seed}.json")
                            assert prior["hashes"]==d["hashes"] and prior["original"]==pinned[n]
                            assert prior["sources"]==d["sources"]
                            assert prior["errors"][control]==d["errors"][control]
                            assert prior["errors"]["structured"]==d["errors"]["structured"]
                    records.append(d)
                yield from summarize(device,n,mask,control,records)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cuda-inputs",type=Path,help="independently check all CUDA input streams in this directory")
    mode.add_argument("--write",action="store_true",help="regenerate masked-pairs.csv")
    args = parser.parse_args()
    if args.cuda_inputs:
        check_inputs(args.cuda_inputs)
        raise SystemExit(0)
    rows = list(audit())
    out = StringIO()
    writer = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if args.write:
        TABLE.write_text(out.getvalue())
    assert out.getvalue()==TABLE.read_text()
    print("Verified",len(rows)//3,"matched comparisons with two seeds and eight rounds per seed.")
