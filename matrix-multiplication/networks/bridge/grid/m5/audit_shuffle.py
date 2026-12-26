"""Offline checks for both shuffled W16 comparisons. Add --rebuild to regenerate the maps."""
import argparse
import csv
import io
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import audit_w16 as prior
import measure_shuffle as fused
import pair_shuffle as paired
from measure_w16 import HERE, N, ag, p

DIRECT = HERE/"shuffle.json"
PAIR = HERE/"pair-shuffle.json"
PLANS = {
    "direct": ("1ff19897122ea9fba2c3244da721b16d5507f9e3749b50fc6faf807c44811243",
               "054dec9d1761688d2078aa5a3d767f07adb51f3889548565508f6628effa9e6a"),
    "original": ("fefa782fe062a680f25d856bb47f003e85aca7ee44c512be70b17ac2c475e4f5",
                 "8220c58ad5784a95e05bebac4488e137598e4f80b5ca0eb65e4234546cdac29d")}


def verify(data, baseline, control, rebuild=False):
    impl = fused if control == "direct" else paired
    labels = [control, "weighted"]
    assert data["control"] == control and data["source_sha256"] == impl.pins()
    assert data["start"] < data["end"] and 0 < data["prepare_ms"] < float("inf")
    for field in ("q","t","leaf","rounds","seeds","numpy","tolerance","build","slabs","table_sha256"):
        assert data[field] == baseline[field]
    counts = baseline["counts"].copy()
    full = baseline["sizes"]
    compact = {k:v for k,v in full.items() if k not in ("x","y")}
    workspace = dict(weighted=sum(compact.values())-12*N*N)
    if control == "direct":
        assert data["sizes"] == compact
        workspace["direct"] = 0
    else:
        assert data["sizes"] == full
        workspace["original"] = sum(full.values())-12*N*N
        counts["original"] = counts["weighted"]
    assert data["counts"] == counts
    for seed, old, row, sha in zip(p.SEEDS, baseline["cases"], data["cases"], PLANS[control], strict=True):
        assert row["seed"] == seed and row["inputs"] == old["inputs"]
        assert row["plan_sha256"] == sha and row["entries"] == N*N
        assert row["order"] == ag.orders(seed, control, 4)
        assert row["free_pct_before"] >= 25 and row["workspace_bytes"] == workspace
        native = row["native"]
        assert native["device"] == "Apple M5" and native["buffer_bytes"] == data["sizes"]
        assert native["warmups"] == 2 and native["warmup_order"] == labels
        assert not native["metal_fast_math"] and not native["mps_allow_reduced_precision"]
        assert sum(data["sizes"].values()) < native["recommended_max_working_set_bytes"]
        assert native["measured_start_unix"] < native["measured_end_unix"]
        assert set(row["errors"]) == set(native["warmup_hashes"]) == set(labels)
        for m in labels:
            ref = old["errors"]["weighted" if m == "original" else m]
            assert row["errors"][m] == ref, (seed, m, "output hash or error differs from w16.json")
            assert native["warmup_hashes"][m] == ref["sha256"]
            for clock in ("gpu_ms","wall_ms"):
                ts = row[clock][m]
                assert len(ts) == 4 and all(isfinite(t) and t > 0 for t in ts)
    if rebuild:
        import numpy as np
        with TemporaryDirectory(dir=HERE) as folder:
            meta = impl.serialize(Path(folder))
            for key in ("table_sha256","sizes","slabs"):
                assert meta[key] == data[key]
            for row in data["cases"]:
                plan = meta["plan"] | {"order":row["order"]}
                assert p.digest(p.payload(plan)) == row["plan_sha256"]
                raw = ag.schedule.inputs(np, 1, N, row["seed"])
                assert row["inputs"] == dict(zip("ab", map(p.digest, raw), strict=True))
    assert ag.summarize(data) == data["summary"]
    return data["summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct",type=Path,default=DIRECT)
    parser.add_argument("--pair",type=Path,default=PAIR)
    parser.add_argument("--rebuild",action="store_true",help="rebuild all three plans and inputs with NumPy")
    parser.add_argument("--write",type=Path,help="new CSV path")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions")
    baseline = json.loads(prior.RECORD.read_bytes())
    prior.verify(baseline)
    rows = []
    for control,path in (("direct",args.direct),("original",args.pair)):
        summary = verify(json.loads(path.read_bytes()),baseline,control,args.rebuild)
        rows.append(dict(source=path.name,**summary))
    out = io.StringIO()
    writer = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    text = out.getvalue()
    assert text.splitlines()[0] == (HERE/"summary.csv").read_text().splitlines()[0]
    if args.write:
        with args.write.open("x") as f:
            f.write(text)
    elif (args.direct.resolve(),args.pair.resolve()) == (DIRECT,PAIR):
        assert text.encode() == (HERE/"shuffle.csv").read_bytes()
    print(text,end="")


if __name__=="__main__":
    main()
