"""Check the dense W16 Metal run without a GPU and reproduce its paired summary."""
import argparse
import csv
import io
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import measure_w16 as run
from measure_w16 import HERE, N, ag, p

RECORD = HERE/"w16.json"
TABLE = "5d17b8808da94d61301b387e393556d37ff1aa8681ddb9ddd61365ade6ecbe70"
PLANS = ("27d9ed4bd513d62ace94b47c10221e38f7a690e3d537df5eeb0d9ce982550593",
         "c900b0d86cb1f1883cd09ea8f1d1a685b9ce93c1cc2cc12270ad4573337c0e87")


def regenerate(data):
    """Rebuild the exact MSL dispatch list, all signs, FP32 scales and matrix hashes."""
    import numpy as np
    with TemporaryDirectory(dir=HERE) as d:
        root = Path(d)
        meta = run.serialize(root)
        assert all(meta[k] == data[k] for k in ("sizes", "table_sha256", "slabs"))
        assert (root/"table").stat().st_size == data["sizes"]["table"]
        assert sum(step["threads"] for step in meta["plan"]["methods"]["weighted"]
                   if step["name"] == "tile_product") == data["counts"]["weighted"]["gates_per_path"]*16
        for row in data["cases"]:
            plan = meta["plan"] | {"order": row["order"]}
            assert p.digest(p.payload(plan)) == row["plan_sha256"]
            raw = ag.schedule.inputs(np, 1, N, row["seed"])
            assert row["inputs"] == dict(zip("ab", map(p.digest, raw), strict=True))


def verify(data):
    assert data["source_sha256"] == run.pins() and data["build"] == p.BUILD
    assert data["start"] < data["end"] and 0 < data["prepare_ms"] < float("inf")
    assert data["tolerance"] == p.LIMIT == 3e-5
    assert data["table_sha256"] == TABLE and data["slabs"] == 321
    cuda = json.loads((HERE.parent/"main-1-direct.json").read_bytes())
    ag.verify(cuda)
    for key in ("seeds", "rounds", "q", "t", "leaf", "control", "counts", "numpy"):
        assert data[key] == cuda[key]
    assert data["counts"] == ag.counts(1, 16, 4) and data["counts"]["m"] == 3
    assert data["seeds"] == list(p.SEEDS) and data["rounds"] == 4
    prior = json.loads((HERE.parents[1]/"metal"/"m5.json").read_bytes())
    direct = {r["seed"]: r for r in prior["cases"] if r["q"] == 1 and r["width"] == N}
    total = sum(data["sizes"].values())
    assert total <= 2112*p.MIB and all(data["sizes"][k] == 4*N*N for k in ("a","b","out"))
    for i, (row, seed, plan) in enumerate(zip(data["cases"], p.SEEDS, PLANS, strict=True)):
        assert row["seed"] == seed and row["plan_sha256"] == plan
        assert row["order"] == cuda["cases"][i]["order"] == ag.orders(seed, "direct", 4)
        assert row["inputs"] == direct[seed]["inputs"] and row["entries"] == N*N
        assert row["errors"]["direct"] == direct[seed]["errors"]["direct"]
        assert row["workspace_bytes"] == {"direct": 0, "weighted": total-12*N*N}
        native = row["native"]
        assert native["device"] == "Apple M5" and native["buffer_bytes"] == data["sizes"]
        assert native["warmups"] == 2 and native["warmup_order"] == ["direct","weighted"]
        assert 25 <= row["free_pct_before"] and total < native["recommended_max_working_set_bytes"]
        assert not native["metal_fast_math"] and not native["mps_allow_reduced_precision"]
        assert native["measured_start_unix"] < native["measured_end_unix"]
        assert set(row["errors"]) == set(native["warmup_hashes"]) == {"direct", "weighted"}
        for m, err in row["errors"].items():
            assert err["sha256"] == native["warmup_hashes"][m] and len(bytes.fromhex(err["sha256"])) == 32
            assert 0 <= err["relative_frobenius"] < p.LIMIT
            assert 0 <= err["max_absolute"] < float("inf")
            for clock in ("gpu_ms", "wall_ms"):
                ts = row[clock][m]
                assert len(ts) == 4 and all(isfinite(t) and t > 0 for t in ts)
    assert data["summary"] == ag.summarize(data)
    return data["summary"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=RECORD)
    parser.add_argument("--rebuild", action="store_true", help="recreate maps and inputs with NumPy")
    parser.add_argument("--write", type=Path, help="new CSV destination")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions")
    data = json.loads(args.report.read_bytes())
    row = dict(source=args.report.name, **verify(data))
    if args.rebuild:
        regenerate(data)
    text = io.StringIO()
    out = csv.DictWriter(text, fieldnames=list(row), lineterminator="\n")
    out.writeheader()
    out.writerow(row)
    assert text.getvalue().splitlines()[0] == (HERE.parent/"summary.csv").read_text().splitlines()[0]
    if args.write:
        with args.write.open("x") as f:
            f.write(text.getvalue())
    elif args.report.resolve() == RECORD:
        assert text.getvalue().encode() == (HERE/"summary.csv").read_bytes()
    print(text.getvalue(), end="")
