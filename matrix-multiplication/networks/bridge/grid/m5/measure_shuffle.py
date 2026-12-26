"""Single dense W16 grid with fused operand joins and SIMD-shuffle leaf products."""
import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import measure_w16 as base
from measure_w16 import HERE, p

SHADER = HERE/"shuffle.metal"
original_pins = base.pins
original_serialize = base.serialize


def pins():
    return original_pins() | {str(path.relative_to(p.MM)):p.digest(path.read_bytes())
                              for path in (Path(__file__).resolve(),SHADER)}


def serialize(root):
    """Check the original plans before rewriting exactly three calls per slab."""
    meta = original_serialize(root)
    plan = meta["plan"]
    prior = json.loads((HERE/"w16.json").read_bytes())
    for key in ("sizes","slabs","table_sha256"):
        assert meta[key] == prior[key]
    for row in prior["cases"]:
        raw = p.payload(plan | {"order":row["order"]})
        assert p.digest(raw) == row["plan_sha256"]
    old = plan["methods"]["weighted"]
    new = []
    stages = iter(old)
    for left in stages:
        if left["name"] != "join_pair":
            new.append(left)
            continue
        right, multiply = next(stages), next(stages)
        assert right["name"] == "join_pair" and multiply["name"] == "tile_product"
        assert left["buffers"] == ["A","x","table"] and right["buffers"] == ["B","y","table"]
        assert multiply["buffers"] == ["x","y","z"]
        assert left["threads"] == right["threads"] == multiply["threads"]
        assert multiply["threads"]%16 == 0
        new.append(dict(name="fused_product",source=SHADER.name,threads=multiply["threads"],
                        buffers=["A","B","z","table"],params=left["params"]+right["params"]))
    kinds = Counter(s["name"] for s in new)
    assert kinds["fused_product"] == meta["slabs"] == 321
    assert not kinds["join_pair"] and not kinds["tile_product"]
    points = sum(s["threads"]//16 for s in new if s["name"]=="fused_product")
    assert points == prior["counts"]["weighted"]["gates_per_path"]
    plan["methods"]["weighted"] = new
    for buf in ("x","y"):
        assert all(buf not in stage["buffers"] for stage in new)
        del meta["sizes"][buf], plan["buffers"][buf]
    (root/SHADER.name).write_bytes(SHADER.read_bytes())
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or args.output.exists():
        parser.error("Enable assertions and choose a new output file")
    with patch.multiple(base,pins=pins,serialize=serialize):
        base.measure_all(args.output)
