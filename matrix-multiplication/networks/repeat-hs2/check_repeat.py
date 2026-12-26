"""Verify the repeat against the original 12 HS2 comparisons and rebuild the tables."""
import argparse
import csv
from io import StringIO
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import pair_report as pairs
import check_masked_pairs as masks
import live_cuda
import stages_cuda as stages
import warmup_cuda as warmup

APPLE_KEYS = ("seed","device","inputs","sources","plan_sha256","driver_sha256","shaders",
              "stats","order","warmups","warmup_order","buffer_bytes","warmup_hashes",
              "limit","metal_fast_math","mps_allow_reduced_precision","errors")
CUDA_KEYS = ("seed","order","hashes","norm","errors","replay")


def read(path):
    return json.loads(path.read_bytes())


def saved(samples):
    return round(100*median(1-x/y for x,y in samples),6)


def check_inputs(device,n,product,original,copies):
    for ref,case in zip(original,copies,strict=True):
        for field in APPLE_KEYS if device=="M5" else CUDA_KEYS:
            assert case[field]==ref[field],(device,n,product,ref["seed"],field)
        if device=="M5":
            assert ref["measured_end_unix"]<case["measured_start_unix"]<case["measured_end_unix"]
            assert all(e["passed"] and e["sha256"]==case["warmup_hashes"][label]
                       for label,e in case["errors"].items())
        for clock in (("samples_ms","submit_ms") if device=="M5" else ("gpu_ms","wall_ms")):
            assert ref[clock]!=case[clock], "same samples in both runs"


def main_rows(by_seed=None):
    files = live_cuda.export_checkout()
    pins = live_cuda.verify_sources(files)
    with (HERE.parent/"paired-products.csv").open() as stream:
        previous = list(csv.DictReader(stream))
    for device,n,product,candidate,control,original in pairs.comparisons():
        if control!="hs2" or candidate=="fused":
            continue
        if product=="GG":
            if device=="M5":
                copies = [read(HERE/"m5-dense"/f"confirmation-{n}-{c['seed']}.json") for c in original]
            else:
                new = read(HERE/"cuda-dense"/f"d2-pairs-{n}-a6000.json")
                old = read(HERE.parent/f"d2-pairs-{n}-a6000.json")
                assert new["sources"]==pins[n]
                for field in ("device","gpu","driver","runtime","cupy","numpy","tf32","n",
                              "sources","pair_sources","cublas","limit_gib","relative_error_limit"):
                    assert new[field]==old[field],field
                copies = new["cases"]
                assert all(case["warmups"]==1 for case in copies)
        else:
            right = next(name for name,key in pairs.MASKS.items() if key==product)
            if device=="M5":
                copies=[read(HERE/"m5-masks"/f"m5-{n}-{right}-{s}.json") for s in pairs.SEEDS]
            else:
                size=sum(json.loads(files[f"{n}/plan.json"])["buffers"].values())
                copies=[read(HERE/"cuda-masks"/f"{n}-{right}-{s}-hs2.json") for s in pairs.SEEDS]
                for seed,c,ref in zip(pairs.SEEDS,copies,original,strict=True):
                    masks.cuda_audit(n,right,seed,control,c,pins[n],size)
                    assert all(c[k]==ref[k] for k in ("driver","runtime","cublas","gpu","numpy","cupy"))
            list(masks.summarize(device,n,right,control,copies))
        check_inputs(device,n,product,original,copies)
        row,detail=pairs.summarize(device,n,product,candidate,control,copies)
        prior,old_inputs=pairs.summarize(device,n,product,candidate,control,original)
        if by_seed is not None:
            for before,after in zip(old_inputs,detail,strict=True):
                r=dict(device=device,order=n,product=product,candidate=candidate,
                       control=control,seed=after["seed"],rounds=8)
                for clock in ("gpu","wall"):
                    x,y=after[clock]
                    r[clock+"_candidate_ms"]=round(median(x),6)
                    r[clock+"_control_ms"]=round(median(y),6)
                    r[clock+"_saved_pct"]=saved(list(zip(x,y,strict=True)))
                    r[clock+"_wins"]=sum(a<b for a,b in zip(x,y,strict=True))
                    r[clock+"_previous_pct"]=saved(list(zip(*before[clock],strict=True)))
                by_seed.append(r)
        assert {k:str(v) for k,v in prior.items()} in previous
        for clock in ("gpu","wall"):
            k=clock+"_saved_pct"
            row["previous_"+k]=prior[k]
            row[clock+"_change_pp"]=round(row[k]-prior[k],6)
            values=[(x,y) for d in detail for x,y in zip(*d[clock],strict=True)]
            row[clock+"_saved_ms"]=round(median(y-x for x,y in values),6)
            row[clock+"_rounds_3_to_8_pct"]=saved([pair for i,pair in enumerate(values) if i%8>=2])
        yield row


def warmup_rows():
    target = HERE/"cuda-warmup-10240.json"
    data = read(target)
    assert data["diagnostic"]==warmup.metadata()
    name = "d2-pairs-10240-a6000.json"
    old = read(HERE.parent/name)
    check_inputs("A6000",10240,"GG",old["cases"],data["cases"])
    for k in ("gpu","device","sources","pair_sources","driver","runtime","tf32","cublas","numpy","cupy"):
        assert data[k]==old[k]
    for case in data["cases"]:
        assert case["additional_untimed_calls"]==["hs2","d2"]*5
        assert case["total_warmups_per_method"]==6
    for label,results in (("original",old),("repeat",read(HERE/"cuda-dense"/name)),("extended",data)):
        _,inputs=pairs.summarize("A6000",10240,"GG","d2","hs2",results["cases"])
        for clock in ("gpu","wall"):
            rows=[(i,case["first"][i],x,y) for case in inputs
                  for i,(x,y) in enumerate(zip(*case[clock],strict=True))]
            for cut,include in (("all",lambda i,f:True),("first",lambda i,f:i==0),
                                ("rounds_2_to_8",lambda i,f:i>0),("rounds_3_to_8",lambda i,f:i>1),
                                ("D2_first",lambda i,f:f),("HS2_first",lambda i,f:not f)):
                selected=[(x,y) for i,f,x,y in rows if include(i,f)]
                x,y=zip(*selected)
                yield dict(session=label,warmups=6 if label=="extended" else 1,clock=clock,
                           subset=cut,rounds=len(selected),d2_ms=round(median(x),6),
                           hs2_ms=round(median(y),6),saved_pct=saved(selected),
                           wins=sum(a<b for a,b in selected))


def stage_rows():
    files=live_cuda.export_checkout()
    for n in stages.ORDERS:
        for label,values in stages.audit(n,json.loads(files[f"{n}/plan.json"]),HERE).items():
            yield dict(order=n,method=label,**values)


def verify(filename,rows,write):
    contents=StringIO()
    writer=csv.DictWriter(contents,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if write:
        (HERE/filename).write_text(contents.getvalue())
    assert (HERE/filename).read_text()==contents.getvalue(),filename


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    by_seed=[]
    rows=list(main_rows(by_seed))
    assert len(by_seed)==25
    assert len(rows)==12 and sum(r["rounds"] for r in rows)==200
    verify("summary.csv",rows,args.write)
    verify("inputs.csv",by_seed,args.write)
    verify("warmups.csv",list(warmup_rows()),args.write)
    verify("stages.csv",list(stage_rows()),args.write)
    print("Verified 12 matched repeats, 200 rounds, both clocks, warm-up and stage diagnostics.")
