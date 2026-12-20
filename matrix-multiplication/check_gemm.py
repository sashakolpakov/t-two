"""Recreate the GPU plans and check the native measurement records without GPU work."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

import accelerate_bench as cpu
import blocked_bench as bb
import real_tiles as rt
import stream_gemm as sg
import stream_maps
import tile_bench as tb
import vendor_gemm as vg

HERE = sg.HERE
ORDERS = (2048,3072,4096)
LARGE = (4096,6144,8192)


def inputs(n,seed,real):
    rng = np.random.default_rng(seed)
    result = {}
    for key in ("a","b"):
        h = sha256()
        for _ in range(n//128):
            shape = (128,n) if real else (128,n,2)
            h.update(rng.standard_normal(shape,dtype=np.float32))
        result[key] = h.hexdigest()
    return result


def errors(d,labels,failed=()):
    assert d["limit"]==sg.LIMIT==2e-4
    assert set(d["errors"])==set(labels)
    for k,v in d["errors"].items():
        assert v["entries"]==d["n"]**2
        assert 0<v["max_abs"]<math.inf and len(bytes.fromhex(v["sha256"]))==32
        assert 0<v["relative_frobenius"]<math.inf
        assert v["passed"]==(v["relative_frobenius"]<sg.LIMIT)==(k not in failed)


def review(file,mod,n,seed,axes=None):
    d = json.loads((HERE/file).read_bytes())
    real = mod in (bb,rt)
    assert d["sources"]=={x:sg.digest(HERE/x) for x in mod.SOURCES}
    assert d["build"]==vg.BUILD and d["device"]=="Apple M5"
    assert d["n"]==n and d["seed"]==n+seed and d["warmups"]==1 and len(d["order"])==8
    assert d["threads_per_threadgroup"]==256 and d["warmup_order"]==sorted(mod.LABELS)
    assert not d["mps_allow_reduced_precision"] and not d["metal_fast_math"]
    assert d["start"]<d["end"]
    assert all(d["inputs"][k]==v for k,v in inputs(n,d["seed"],real).items())
    if mod is vg:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Size and hashes of A and B were checked above. Simulate just their lengths.
            for key in ("a","b"):
                with (root/key).open("wb") as f:
                    f.truncate(8*n*n)
            plan,stats,sizes,packed,shaders = vg.inputs(root,n,axes,d["cycles"],d["seed"])
            assert sizes==d["required_bytes"] and shaders==d["shaders"]
            assert all(d["inputs"][k]==v for k,v in packed.items() if k not in ("a","b"))
            expected = {key:val if isinstance(val,int) else (root/val).stat().st_size
                        for key,val in plan["buffers"].items()}
            assert expected==d["buffer_bytes"]
        assert vg.summary(d)==d["summary"]
        errors(d,mod.LABELS,["tensor_float"])
    else:
        plan,shader,stats = mod.specification(n,d["seed"],d["cycles"])
        assert {k:tb.digest(v) for k,v in shader.items()}==d["shaders"]
        assert mod.summarize(d)==d["summary"]
        assert {k:v if isinstance(v,int) else (4 if real else 8)*n*n
                for k,v in plan["buffers"].items()}==d["buffer_bytes"]
        if mod is bb:
            assert d["runner_sha256"]==tb.digest(bb.runner())
        for v in stats.values():
            assert v["total"]==2*v["products"]-v["products"]//v["leaf"]+v["linear"]
        errors(d,mod.LABELS)
    assert json.loads(json.dumps(stats))==d["stats"]
    assert d["plan_sha256"]==tb.digest(json.dumps(plan,sort_keys=True))
    assert plan["order"]==d["order"] and plan["warmups"]==d["warmups"]
    assert all(sorted(row)==sorted(mod.LABELS) for row in d["order"])
    print(file,"OK",d["summary"]["samples_ms"]["median_ms"])
    return d


def check_weights():
    def weights(forms):
        return [math.prod(sum(x*x for x in row) for row in rows)
                for rows in zip(*forms,strict=True)]
    assert weights([rt.coeffs(i) for i in range(3)])==[4,1,4,4,8,27,8]
    assert weights(bb.forms())==[8,4,4,4,4,4,4]


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    check_weights()
    axes = dict(free=stream_maps.build(0),pinned=stream_maps.build(1))
    ratios = []
    for n in ORDERS:
        ref = review(f"vendor-{n}.json",vg,n,241220,axes)
        for tag,seed in (("",241220),("repeat-",791019)):
            d = review(f"tile-{tag}{n}.json",tb,n,seed)
            if not tag:
                for label in ("mps_basis","mps_gauss"):
                    assert d["errors"][label]["sha256"]==ref["errors"][label]["sha256"]
            for key in ("mps","serial","one","two"):
                ratios.append(d["errors"][key+"_basis"]["relative_frobenius"]/
                              d["errors"][key+"_gauss"]["relative_frobenius"])
    print("Three-point / Gauss error ratios",min(ratios),max(ratios))
    for n in LARGE:
        review(f"real-tile-{n}.json",rt,n,241220)
        d = review(f"blocked-{n}.json",bb,n,791019)
        ms = d["samples_ms"]
        ref = min(("mps","blocks2","blocks4","blocks8"),key=lambda k:median(ms[k]))
        for k in ("two","three","strassen2","strassen3"):
            pairs = [1-x/y for x,y in zip(ms[k],ms[ref],strict=True)]
            print(n,k,ref,"saved",1-median(ms[k])/median(ms[ref]),"paired",median(pairs),
                  "wins",sum(x>0 for x in pairs))
    # The initial origin convention is a preserved negative test, outside the timing tables.
    rejected = HERE/"rejected-block-origin"
    d = json.loads((rejected/"blocked-4096.json").read_bytes())
    assert sg.digest(rejected/"blocked_mps.inc")==d["sources"]["blocked_mps.inc"]
    errors(d,bb.LABELS,("blocks2","blocks4","blocks8"))
    c = json.loads((HERE/"accelerate-results.json").read_bytes())
    assert c["sources"]=={f:sg.digest(HERE/f) for f in cpu.SOURCES} and c["build"]==cpu.BUILD
    for n,r in zip(ORDERS,c["results"],strict=True):
        assert r["n"]==n and r["seed"]==n+241220 and r["api"]=="cblas_cgemm"
        assert len(r["samples_ms"])==r["rounds"]==8 and r["warmups"]==1
        assert all(math.isfinite(x) and x>0 for x in r["samples_ms"])
        assert r["median_ms"]==median(r["samples_ms"])
        assert r["inputs"]==inputs(n,r["seed"],False)
        assert sg.digest(HERE/f"vendor-{n}.json")==r["vendor_sha256"]
        errors(r,("accelerate",))
        print("Accelerate",n,r["median_ms"])


if __name__=="__main__":
    main()
