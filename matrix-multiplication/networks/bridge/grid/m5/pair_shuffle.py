"""Pair the original and shuffled Metal W16 in a single shared allocation."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import measure_shuffle as fused
from measure_shuffle import base, p

LABELS = ("original","weighted")


def pins():
    path=Path(__file__).resolve()
    return fused.pins() | {str(path.relative_to(p.MM)):p.digest(path.read_bytes())}


def serialize(root):
    before = []
    def remember(path):
        meta = base.serialize(path)
        before.append(deepcopy(meta))
        return meta
    # Keep the exact original dispatch list for one side and fuse the other.
    with patch.object(fused,"original_serialize",remember):
        after = fused.serialize(root)
    reference, = before
    record = json.loads((base.HERE/"shuffle.json").read_bytes())
    assert after["table_sha256"] == record["table_sha256"]
    for row in record["cases"]:
        raw = p.payload(after["plan"]|{"order":row["order"]})
        assert p.digest(raw)==row["plan_sha256"]
    methods = reference["plan"]["methods"]
    del methods["direct"]
    methods[LABELS[0]]=methods["weighted"]
    methods[LABELS[1]]=after["plan"]["methods"]["weighted"]
    return reference


def execute(output):
    from datetime import datetime, timezone
    import gc
    import measure
    import numpy as np
    import subprocess
    from tempfile import TemporaryDirectory
    from time import perf_counter

    data = dict(start=datetime.now(timezone.utc).isoformat(),q=1,t=16,leaf=4,
                control=LABELS[0],candidate=LABELS[1],rounds=4,seeds=list(p.SEEDS),
                counts=base.ag.counts(1,16,4),source_sha256=pins(),numpy=np.__version__,
                tolerance=p.LIMIT,cases=[],build=p.BUILD)
    with TemporaryDirectory(dir=base.HERE) as d:
        root=Path(d)
        measure.guard(root,2112*p.MIB)
        start=perf_counter()
        meta=serialize(root)
        data["prepare_ms"]=1000*(perf_counter()-start)
        data.update({k:v for k,v in meta.items() if k!="plan"})
        gc.collect()
        (root/base.SHADER.name).write_bytes(base.SHADER.read_bytes())
        (root/"native.mm").write_text(p.deferred_validation.driver_source())
        subprocess.run(p.BUILD,cwd=root,check=True)
        orders=base.ag.orders
        def paired(seed,control,rounds):
            assert control=="direct"
            return orders(seed,LABELS[0],rounds)
        with patch.object(base.ag,"orders",paired):
            for seed in p.SEEDS:
                row=base.timed(root,meta,seed)
                workspace=sum(meta["sizes"].values())-12*base.N**2
                row["workspace_bytes"]={LABELS[0]:workspace,
                                        LABELS[1]:workspace-meta["sizes"]["x"]-meta["sizes"]["y"]}
                data["cases"].append(row)
                print(seed,row["errors"],row["gpu_ms"],flush=True)
    data["end"]=datetime.now(timezone.utc).isoformat()
    data["counts"][LABELS[0]]=data["counts"]["weighted"].copy()
    data["summary"]=base.ag.summarize(data)
    with output.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")
    print(data["summary"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if not __debug__ or args.output.exists():
        parser.error("Enable assertions and choose a new output file")
    execute(args.output)
