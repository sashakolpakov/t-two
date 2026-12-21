"""Check the rank-duel records from the pinned archive, without a device run."""
from argparse import ArgumentParser
from fractions import Fraction as F
import json
from math import prod
from pathlib import Path
from statistics import median

import balanced_duel as bd
import balance48
import catalogue
import check_gemm
import four_left
import orbit_maps as om
import rank_duel as rd
import stream_gemm as sg
import tile_bench as tb
import vendor_gemm as vg

HERE = sg.HERE


def weights(tapes):
    rows = list(map(four_left.vectors,tapes))
    return [prod(balance48.energy(row) for row in term) for term in zip(*rows,strict=True)]


def identities(source):
    balance48.check(source)
    tapes = rd.archive(source)
    assert sum(weights(tapes["g"]))==512
    assert sum(weights(tapes["l"]))==F(32405,8)
    assert sum(om.check_binary("s"))==32
    assert sum(om.check_binary("r"))==32
    assert sum(om.check_binary("z"))==F(2899,128)
    assert abs(sum(om.check_binary("q"))-200/9)<1e-12


def check_record(path,n,seed,cycles,source,engine,labels):
    d = json.loads(path.read_bytes())
    assert d["n"]==n and d["seed"]==seed+n and d["cycles"]==cycles
    assert d["labels"]==labels and d["warmups"]==1 and d["warmup_order"]==sorted(labels)
    assert d["build"]==vg.BUILD and d["device"]=="Apple M5"
    assert not d["mps_allow_reduced_precision"] and not d["metal_fast_math"]
    assert d["threads_per_threadgroup"]==256 and d["start"]<d["end"]
    assert d["archive"]==catalogue.CATALOGUE[4][1]==sg.digest(source)
    files = rd.SOURCES+rd.LILLE+(("balanced_duel.py",) if engine is bd else ())
    hashes = {name:sg.digest(HERE/name) for name in files}
    if path.name=="duel-4096.json":
        # The harness was renamed immediately after this trial, with only the
        # self-name in SOURCES changed. Preserve the receipt as actually run.
        current = (HERE/"rank_duel.py").read_text()
        assert current.count('"rank_duel.py"')==1
        del hashes["rank_duel.py"]
        hashes["orbit_bench.py"] = tb.digest(current.replace('"rank_duel.py"','"orbit_bench.py"'))
    assert hashes==d["sources"]
    plan,shaders,stats = engine.specification(n,labels,seed+n,cycles,source)
    assert tb.digest(json.dumps(plan,sort_keys=True))==d["plan_sha256"]
    assert plan["order"]==d["order"] and stats==d["stats"]
    assert {k:tb.digest(s) for k,s in shaders.items()}==d["shaders"]
    assert {k:4*n*n if isinstance(x,str) else x for k,x in plan["buffers"].items()}==d["buffer_bytes"]
    assert d["inputs"]==check_gemm.inputs(n,seed+n,True)
    assert rd.summarize(d)==d["summary"]
    check_gemm.errors(d,labels)
    for label,row in stats.items():
        m = row["leaf"]
        assert row["products"]==row["batch"]*row["groups"]*m**3
        assert row["total"]==row["linear"]+row["batch"]*row["groups"]*(2*m-1)*m*m
    m = n//8
    assert stats["fixed3"]["total"]==(686*m+1331)*m*m
    assert stats["g3"]["total"]==(672*m+2822)*m*m
    if engine is bd:
        assert stats["qg3"]["total"]==(672*m+3686)*m*m
    else:
        assert d["errors"]["fixed3"]["sha256"]==d["errors"]["ss3"]["sha256"]
    print(path.name,d["summary"]["samples_ms"]["median_ms"])
    return d


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,required=True)
    args = ap.parse_args()
    if not __debug__:
        ap.error("enable assertions")
    identities(args.source)
    for n in (4096,6144,8192):
        check_record(HERE/f"duel-{n}.json",n,138927,1,args.source,rd,
                     "fixed2 fixed3 ss3 ss4 qq3 qq4 l3 g3".split())
        comparisons = {k:[] for k in ("g3","qg3")}
        for prefix,seed in (("",628147),("repeat-",904711)):
            d = check_record(HERE/f"balanced-{prefix}{n}.json",n,seed,4,args.source,bd,
                             "fixed2 fixed3 g3 qg3".split())
            for k in comparisons:
                raw = d["samples_ms"]
                ref = "fixed3"
                comparisons[k].extend(1-x/y for x,y in zip(raw[k],raw[ref],strict=True))
                error = d["errors"]
                print(k,"vs three levels, error saved",
                      1-error[k]["relative_frobenius"]/error[ref]["relative_frobenius"])
        for k,v in comparisons.items():
            print(n,k,"paired GPU time saved",median(v),"wins",sum(x>0 for x in v),"/",len(v))


if __name__=="__main__":
    main()
