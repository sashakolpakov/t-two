"""Logical FP32 references and scalar operations for the width-2048 CUDA runs.

The unqualified methods use stream.py or signed.py. The fused methods use
sparse_join.py or the final signed split in signed_fused.py / sparse_control.py.
This covers the q=1 dense block and q=16 cycle, including compact input and
output arrays. It does not model the separate dense bands.py implementation.

Each global data-array read or write costs four bytes, even if repeated.
An update reads and writes its destination. Coefficients, metadata, registers,
shared memory, compilation, input generation and validation are excluded.
No inference about cache hits, instruction fusion or physical DRAM traffic is
made. Operations use the manuscript's scalar count, including nonunit scales
and counting an FMA as one product and one addition.

Run python3 -B block_counts.py for consistency checks and totals. The map constants
can independently be rebuilt with python3 -B ../access.py --rebuild.
"""
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import access

METHODS = ("weighted", "signed", "weighted_fused", "signed_fused")
STAGES = ("inputs", "last", "project", "outer")


def _grid(c, fused):
    """Count whole map stacks, then iterate over the live points only."""
    a, b, d = c["active_a"], c["active_b"], c["outputs"]
    paths = c["paths"]
    r = c["weighted"]["gates_per_path"]
    u = c["weighted"]["leaf"]
    area = u*u
    assert (r, u) == (31969861, 4)
    x, y, z = access.INCIDENCES
    alpha, beta, gamma = access.MAPS
    # Each linear map reads one entry per edge and writes one per row.
    # The arithmetic prices also include the final joins and Z projection.
    for name, blocks, edges, refs, price in (
        ("a", a, x, alpha, c["alpha"]), ("b", b, y, beta, c["beta"])
    ):
        yield "inputs", "layout_"+name, 0, blocks*area*access.LAYOUT
        yield "inputs", "map_"+name, blocks*area*(price-(edges-r)), blocks*area*refs

    joined = area*(a*(x-r)+b*(y-r))
    dots = area*r*(2*u*paths-d)  # One sum per path, then paths-d merges.
    if fused:
        # Each joined value is formed once. The cycle holds the unfinished
        # double in registers until the neighboring rectangle contributes.
        yield "last", "join_dots", joined+dots, area*(a*x+b*y+d*r)
    else:
        # Both inputs become global arrays. For each output entry and path
        # stream.dots explicitly reads u left and u right values.
        yield "last", "join_a", area*a*(x-r), area*a*(x+r)
        yield "last", "join_b", area*b*(y-r), area*b*(y+r)
        yield "last", "dots", dots, area*r*(2*u*paths+d)

    # Z stores belong to the preceding kernel. This kernel reads Z through
    # every adjoint edge and writes one projected star per row.
    project_ops = z-access.PROJECTED
    yield "project", "adjoint", area*d*project_ops, area*d*(z+access.PROJECTED)
    yield "outer", "map_c", area*d*(c["gamma"]-project_ops), area*d*gamma
    yield "outer", "layout_c", 0, area*d*access.LAYOUT


def _tree(c, fused):
    """Count all streamed visits, packed levels and leaf products."""
    a, b, d = c["active_a"], c["active_b"], c["outputs"]
    ab, paths = a+b, c["paths"]
    depth, u = c["depth"], c["signed"]["leaf"]
    assert (depth, u) == (8, 8)
    if fused:
        impl = access.signed_fused if d == 1 else access.sparse_control
        layers, _ = impl.schedule(c["width"], depth)
    else:
        layers, _ = access.signed.schedule(c["width"], depth, (a,b,d))

    # signed.maps emits these references per input or output block, per
    # scalar position in the child. Step 0 covers all seven streamed calls:
    # 12 operand reads, 7 writes, then 12 gate reads, 8 accumulator reads
    # and 12 stores. Packed steps load each input quadrant into a variable
    # once. The recovery expressions still name 12 gate terms per split.
    pack_refs = (12+7, 4+7, 16+49)
    recover_refs = (12+8+12, 12+4, 7*12+16)
    nodes = 1
    resumes = []
    for level, (step, side, _) in enumerate(layers):
        # A two-level kernel applies the outer map at four positions and
        # the inner map at seven, with only local temporaries in between.
        cells = nodes*side**2
        splits = 11 if step == 2 else 1
        yield "inputs", f"pack_{level}", cells*ab*5*splits, cells*ab*pack_refs[step]
        resumes.append(("outer", f"recover_{level}", cells*d*8*splits,
                        cells*d*recover_refs[step]))
        # nodes includes every branch already visited. Multiplying by the
        # physical batch length in layers again would overcount these gates.
        nodes *= 7**(step or 1)

    dot_ops = 2*u*paths-d
    if fused:
        assert nodes == 7**(depth-1)
        # Each 2u parent is read once per input and written once per output.
        # The shared banks hold all intermediate transforms and leaf values.
        yield "last", "final_split", nodes*u*u*(5*ab+7*dot_ops+8*d), nodes*4*u*u*(ab+d)
    else:
        assert nodes == 7**depth
        # signed.multiply pairs rows. The generated expressions repeat the
        # right value for each row, so both references count at source level.
        yield "last", "dots", nodes*u*u*dot_ops, nodes*u*u*(2*u*paths+d)
    yield from reversed(resumes)


def _items(q, method):
    if q not in (1,16) or method not in METHODS:
        raise ValueError(f"expected q=1 or 16 and method in {METHODS}")
    c = access.ag.counts(q,16,4)
    base = method.removesuffix("_fused")
    fused = base != method
    model = _grid if base == "weighted" else _tree
    items = list(model(c, fused))
    assert sum(ops for _,_,ops,_ in items) == c[base]["ops"]
    assert all(ops >= 0 and refs > 0 for _,_,ops,refs in items)
    return items


def detail(q, method):
    """Return per-kernel totals. Repeated launches of each map layer are pooled."""
    return {name: dict(ops=ops, bytes=4*refs) for _,name,ops,refs in _items(q, method)}


def stages(q, method):
    """Return access.py's four phases, each with ops and bytes.

    'last' contains joins and dots for either grid, dots for the staged tree,
    and the last split through recovery for the fused tree. 'project' is the
    Z adjoint on the grid and empty on either tree. 'inputs' and 'outer'
    contain the remaining preparation and recovery, including layout changes.
    """
    result = {key: dict(ops=0, bytes=0) for key in STAGES}
    for stage, _, ops, refs in _items(q, method):
        result[stage]["ops"] += ops
        result[stage]["bytes"] += 4*refs
    return result


def counts(q, method):
    """Return dict(ops=..., bytes=...) for one complete resident multiplication."""
    data = stages(q, method)
    return {key: sum(row[key] for row in data.values()) for key in ("ops", "bytes")}


def verify():
    """Check emitted map references, independent fused totals and staged deltas."""
    for step in (0,1,2):
        code = access.signed.maps(step, 8, 7**step, (1,1,1))
        pack, recover = code.split("void recover")
        for src, dst in (("a[","x["), ("b0[","y[")):
            assert pack.count(src)+pack.count(dst) == (19,11,65)[step]
        refs = sum(recover.count(s) for s in ("z[","c[","+=","-="))
        assert refs == (32,16,100)[step]
    for row in access.rows():
        q, base = row["q"], row["method"]
        fused = base+"_fused"
        result = stages(q, fused)
        assert all(result[k]["bytes"] == row[k] for k in STAGES)
        assert counts(q, fused) == dict(ops=row["ops"], bytes=row["bytes"])
        for method in (base, fused):
            data = detail(q, method)
            assert counts(q, method) == {
                k: sum(v[k] for v in data.values()) for k in ("ops","bytes")}
        if base == "weighted":
            c = access.ag.counts(q,16,4)
            extra = 4*4**2*31969861*(c["active_a"]+c["active_b"]+8*c["paths"])
            assert counts(q,base)["bytes"]-row["bytes"] == extra


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Enable assertions")
    verify()
    writer = csv.DictWriter(sys.stdout, fieldnames=("q","method","ops","bytes"), lineterminator="\n")
    writer.writeheader()
    for q in (1,16):
        for method in METHODS:
            writer.writerow(dict(q=q, method=method, **counts(q, method)))
