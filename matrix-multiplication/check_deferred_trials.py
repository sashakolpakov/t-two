"""Reproduce the delayed-output comparisons from retained data, without Metal."""
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
from unittest.mock import patch

import check_basis_trials as cb
import deferred_trials as dt

ROOT = Path(__file__).resolve().parent


def original(n,seed):
    name = "basis-trials" if n==1024 else "basis-pressure"
    return ROOT/name/f"basis-{n}-{seed}.json"


def audit(record,n,seed):
    assert record["sources"]==dt.pins()
    with (patch.object(cb.ct.cn,"driver_source",dt.dv.driver_source),
          patch.object(cb.bt,"pins",dt.pins)):
        cb.verify(record,n,seed)
    assert record["warmup_hashes"]=={
        k:v["sha256"] for k,v in record["errors"].items()}
    assert set(record["replay_nocache"])==set(cb.LABELS)
    assert all(type(v)==bool for v in record["replay_nocache"].values())
    t0,t3=(datetime.fromisoformat(record[f]).timestamp() for f in ("start","end"))
    t1,t2=(record[f"measured_{k}_unix"] for k in ("start","end"))
    assert t0<t1<t2<t3
    elapsed=sum(sum(v) for v in record["submit_ms"].values())/1000
    assert -0.001<t2-t1-elapsed<1.0
    if n==10240:
        assert any(t1<=t<=t2 for t,_ in record["vm_samples"])
    if seed-n==cb.OFFSETS[0]:
        earlier = json.loads(original(n,seed).read_bytes())
        cb.verify(earlier,n,seed)
        for key in ("device","os","inputs","shaders","plan_sha256","warmup_order",
                    "order","errors","buffer_bytes","stats"):
            assert record[key]==earlier[key],key
        for f,digest in earlier["sources"].items():
            assert record["sources"][f]==digest


def main():
    ap = dt.ArgumentParser(description=__doc__)
    ap.add_argument("--directory",type=Path,default=ROOT/"deferred-trials")
    ap.add_argument("--partial",action="store_true")
    ap.add_argument("--check-summary",action="store_true")
    a = ap.parse_args()
    if not __debug__ or (a.partial and a.check_summary):
        ap.error("enable assertions and use at most one checking mode")
    expected = {f"basis-{n}-{n+t}.json":(n,n+t)
                for n,offsets in dt.ORDERS.items() for t in offsets}
    paths = {p.name:p for p in a.directory.glob("*.json")}
    assert paths and paths.keys()<=expected.keys()
    if not a.partial:
        assert paths.keys()==expected.keys() and not list(a.directory.glob("*.partial"))
    groups = cb.defaultdict(list)
    devices = set()
    for name,(n,seed) in expected.items():
        if name in paths:
            d = json.loads(paths[name].read_bytes())
            audit(d,n,seed)
            devices.add(cb.machine(d))
            groups[n].append(d)
    assert len(devices)==1
    rows = []
    for ds in groups.values():
        for k in ("a","b"):
            assert len({d["inputs"][k] for d in ds})==len(ds)
        for k in ("sources","stats","buffer_bytes","shaders"):
            assert all(d[k]==ds[0][k] for d in ds)
        rows += [cb.summarize(ds,x,y) for x,y in cb.PAIRS]
    out = cb.StringIO()
    writer = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if a.check_summary:
        assert out.getvalue().encode()==(a.directory/"summary.csv").read_bytes()
    sys.stdout.write(out.getvalue())


if __name__=="__main__":
    main()
