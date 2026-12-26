"""Regenerate the offline, two-method comparison and pooled CSV from raw times."""
import argparse
import csv
from io import StringIO
import json
from math import isfinite
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SEEDS = (20261222, 20261223)
MASKS = {"general":"TG", "upper":"TU", "tridiagonal":"TT"}
PLATFORMS = (("M5",10240), ("A6000",10240), ("A6000",20480))


def read(path):
    return json.loads((HERE/path).read_bytes())


def comparisons():
    for device,n in PLATFORMS:
        if device=="M5":
            records = [read(f"hexagon-replay/confirmation-{n}-{seed}.json")
                       for seed in (*SEEDS,20261224)]
        else:
            records = read(f"d2-pairs-{n}-a6000.json")["cases"]
        yield device,n,"GG","d2","hs2",records
        if n==20480:
            yield device,n,"GG","fused","hs2",read("fused-pairs-a6000.json")["cases"]
        for mask,product in MASKS.items():
            for control,folder in (("hs2","hexagon-masks"),("masked_classical","hexagon-paths")):
                if device=="M5":
                    records = [read(f"{folder}/m5-{n}-{mask}-{seed}.json") for seed in SEEDS]
                else:
                    records = [read(f"masked-pairs-cuda/{n}-{mask}-{seed}-{control}.json")
                               for seed in SEEDS]
                yield device,n,product,"structured",control,records
    for device in ("M5","A6000"):
        cases = read(f"dense-pairs-{device.lower()}.json")["cases"]
        for name in ("tetrahedron","bilr"):
            yield device,3072,"GG",name,"dense_strassen",[c for c in cases if c["candidate"]==name]


def summarize(device,n,product,candidate,control,records):
    methods = candidate,control
    apple = device=="M5"
    fields = ("samples_ms","submit_ms") if apple else ("gpu_ms","wall_ms")
    errors = "relative_frobenius" if apple else "relative"
    seeds = (29511,29513) if n==3072 else (*SEEDS,20261224) if apple and product=="GG" else SEEDS
    detail = []
    for seed,case in zip(seeds,records,strict=True):
        assert case["seed"]==seed
        raw = case.get("gpu_raw",case)
        checks = case["gpu_error"] if "gpu_error" in case else case["errors"]
        assert len(raw["order"])==8
        for i in range(0,8,2):
            a,b = raw["order"][i:i+2]
            assert set(a)==set(methods) and a==b[::-1]
        row = {"seed":seed,"first":[labels[0]==candidate for labels in raw["order"]],
               "error":[checks[m][errors] for m in methods]}
        assert all(0<=e<2e-4 for e in row["error"])
        for clock,key in zip(("gpu","wall"),fields):
            row[clock] = [raw[key][m] for m in methods]
            assert all(len(ts)==8 and all(isfinite(t) and t>0 for t in ts) for ts in row[clock])
        detail.append(row)
    output = dict(device=device,order=n,product=product,candidate=candidate,control=control,
                  rounds=len(records)*8)
    for clock in ("gpu","wall"):
        x,y = ([v for r in detail for v in r[clock][i]] for i in (0,1))
        output[clock+"_candidate_ms"] = round(median(x),6)
        output[clock+"_control_ms"] = round(median(y),6)
        output[clock+"_saved_pct"] = round(100*median(1-a/b for a,b in zip(x,y)),6)
        output[clock+"_wins"] = sum(a<b for a,b in zip(x,y))
    for i,label in enumerate(("candidate","control")):
        output[label+"_error"] = max(r["error"][i] for r in detail)
    return output,detail


def audit(rows):
    assert len(rows)==26 and sum(r["rounds"] for r in rows)==424
    keys = {(r["device"],str(r["order"]),r["product"],r["candidate"],r["control"]):r for r in rows}
    assert len(keys)==len(rows)
    matched = 0
    with (HERE/"masked-pairs.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["seed"]!="pooled":
                continue
            peer = keys[row["device"],row["order"],MASKS[row["right"]],"structured",row["control"]]
            for field in row.keys()-{"device","order","right","control","seed"}:
                assert float(row[field])==peer[field.replace("packed","candidate")],field
            matched += 1
    assert matched==18


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true",help="rebuild CSV and standalone HTML")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    data = [summarize(*args) for args in comparisons()]
    rows = [row for row,_ in data]
    audit(rows)
    out = StringIO()
    table = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
    table.writeheader()
    table.writerows(rows)
    template = (HERE/"pair_view.html.in").read_text()
    assert template.count("/*RESULTS*/")==1
    page = template.replace("/*RESULTS*/",json.dumps(data,allow_nan=False,separators=(",",":")))
    for suffix,contents in (("csv",out.getvalue()),("html",page)):
        target = HERE/f"paired-products.{suffix}"
        if args.write:
            target.write_text(contents)
        assert contents==target.read_text(),target
    print("Checked 26 two-method comparisons, 424 rounds, both clocks and the offline viewer.")


if __name__=="__main__":
    main()
