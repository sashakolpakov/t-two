"""Compare the two hosts' actual seeded FP32 streams, using only NumPy for replay."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from structured_cuda import SEEDS, WIDTHS
from structured_metal import digest

HERE = Path(__file__).resolve().parent
SIZE = 2 * (4 * max(WIDTHS))**2


def stream(seed):
    return np.random.default_rng(seed).standard_normal(SIZE,dtype=np.float32)


def compare(remote):
    data = {}
    for seed in SEEDS:
        a = stream(seed)
        b = np.fromfile(remote / f"{seed}.f32",dtype=np.float32)
        assert a.shape == b.shape
        index = np.flatnonzero(a != b)
        assert len(index) < 10000
        data[seed] = dict(m5_sha256=digest(a),a6000_sha256=digest(b),
                          edits=[[int(i),int(a.view(np.uint32)[i]),int(b.view(np.uint32)[i])]
                                 for i in index])
    return data


def streams(seed):
    """Reconstruct both streams and validate the stored deltas against the full digests."""
    data = json.loads((HERE / "block-streams.json").read_text())[str(seed)]
    x = stream(seed)
    hashes = [data["m5_sha256"],data["a6000_sha256"]]
    # On either host the local generator should reproduce one of the two streams.
    source = hashes.index(digest(x))
    arrays = [x,x.copy()]
    previous = -1
    for i,apple,nvidia in data["edits"]:
        assert previous < i < SIZE and abs(apple-nvidia) == 1
        previous = i
        for a,bits in zip(arrays,(apple,nvidia)):
            if a is arrays[source]:
                assert a.view(np.uint32)[i] == bits
            else:
                a.view(np.uint32)[i] = bits
    assert [digest(a) for a in arrays] == hashes
    return dict(zip(("M5","A6000"),arrays))


def input_hashes(values,q,k,upper):
    n = q*k
    # Both generators draw two consecutive C-order arrays before masking.
    a,b = values[:2*n*n].copy().reshape(2,n,n)
    for i in range(q):
        for j in range(q):
            block = np.s_[i*k:(i+1)*k,j*k:(j+1)*k]
            if upper is not None and abs(i-j)>1:
                a[block] = 0
            if upper and i>j:
                b[block] = 0
    return {"a":digest(a),"b":digest(b)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--export",type=Path,help="write two raw streams on the CUDA host")
    action.add_argument("--compare",type=Path,help="on the M5, compare with the exported directory")
    args = parser.parse_args()
    if args.export:
        args.export.mkdir()
        for seed in SEEDS:
            stream(seed).tofile(args.export / f"{seed}.f32")
    else:
        json.dump(compare(args.compare),sys.stdout,indent=1)
        print()
