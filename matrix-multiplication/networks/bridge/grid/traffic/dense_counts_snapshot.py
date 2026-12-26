"""Summarize the exact projection maps and resumed bands on the CPU.

Run from grid, with a bank previously created by plan_bank.py:
  python -B traffic/dense_counts_snapshot.py --snapshot bank32 --output traffic/dense_counts_32.json
For W16 only, --build-16 can replace --snapshot bank16. No cache is written.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
GRID = HERE.parent
sys.path.insert(0, str(GRID))


def pins():
    files = ("bands.py", "dense.py", "plan_bank.py", "stream.py",
             "traffic/dense_counts_snapshot.py")
    return {name: sha256((GRID/name).read_bytes()).hexdigest() for name in files}


def bank_digest(hashes):
    """Compact identifier of the array digests also saved by higher.py."""
    return sha256(json.dumps(hashes, sort_keys=True, separators=(",",":")).encode()).hexdigest()


def array_hashes(p):
    """Mirror plan_bank.create's ordering when constructing W16 in memory."""
    arrays = [p["meta"], p["live"], p["cols"], *p["coords"], *p["lookups"]]
    for slot in p["layers"]:
        for v in slot:
            arrays.extend((v.ptr, v.col))
            if v.scale is not None:
                arrays.append(v.scale)
    return {f"{i}.npy": sha256(memoryview(v).cast("B")).hexdigest()
            for i,v in enumerate(arrays)}


def snapshot(p):
    import numpy as np
    import bands
    t, m, q = p["t"], p["m"], p["q"]
    assert (t,m) in ((16,3),(32,5)) and q == 2*t*t
    # Each type keeps the four exceptional/ordinary prefix symbols. Only
    # equality to slot 0 or 1 matters for the input projections. The exact
    # signed Z edge counts are the leading entries of the two suffix tables.
    hist = np.bincount(np.abs(p["meta"][:,0])-1, minlength=256).astype(np.int64)
    lengths = p["live"].sum(axis=1,dtype=np.int64)
    rank = int(hist @ lengths)
    incidences = []
    for s in (0,1):
        fan = sum((np.arange(256)//4**(3-j)%4 != s).astype(np.int64)
                  for j in (2*s,2*s+1))
        incidences.append(int(hist @ (lengths*fan)))
    incidences.append(int(hist @ p["cols"][:,:,:,0].sum(axis=(1,2),dtype=np.int64)))
    layers = p["layers"]
    sizes = [layers[0][-1].rows, layers[1][-1].rows, layers[2][0].n]
    assert sizes == p["sizes"]
    maps = []
    for i, slot in enumerate(layers):
        edges = sum(len(v.col) for v in slot)
        rows = sum(v.rows for v in slot)
        ops = sum(v.ops for v in slot)
        assert ops + incidences[i] - (rank if i<2 else sizes[i]) == p["maps"][i]
        maps.append(dict(edges=int(edges), rows=int(rows), ops=int(ops)))
    # Use the actual segments emitted by bands.build. A negative destination
    # reads the previous partial sum before writing the new partial sum.
    first = layers[2][0]
    assert first.scale is None
    segments = []
    for dest,ptr,col in bands.segments(first,bands.ranges(p)[4:]):
        assert len(ptr)==len(dest)+1 and ptr[-1]==len(col)
        segments.append(dict(edges=len(col), starts=int(np.count_nonzero(dest>0)),
                             resumes=int(np.count_nonzero(dest<0))))
    assert len(segments)==t+2
    assert sum(s["starts"] for s in segments)==first.rows
    assert sum(s["edges"] for s in segments)==len(first.col)
    digest = bank_digest(p["sha"] if "sha" in p else array_hashes(p))
    return dict(t=t,m=m,q=q,rank=rank,incidences=incidences,stars=list(map(int,sizes)),
                maps=maps,segments=segments,bank_sha256=digest,source_sha256=pins())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--snapshot",type=Path,help="bank16 or bank32 directory")
    mode.add_argument("--build-16",action="store_true")
    parser.add_argument("--output",type=Path,required=True)
    a = parser.parse_args()
    if not __debug__ or a.output.exists() or not a.output.parent.is_dir():
        parser.error("Enable assertions and give a new output path")
    if a.snapshot:
        import plan_bank
        plan = plan_bank.read(a.snapshot)
    else:
        import numpy as np
        import dense
        import stream
        plan = dict(dense.plan(np,stream,16,3),m=3)
    result = snapshot(plan)
    with a.output.open("x") as f:
        json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    print("W", result["t"], "resumes", sum(s["resumes"] for s in result["segments"]),
          "bank", result["bank_sha256"])
