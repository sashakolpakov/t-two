"""Repeat the pinned 8-way comparison with output writes after measurement."""
from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
import json
import math
from pathlib import Path
from unittest.mock import patch
import numpy as np

import basis_trials as bt
import deferred_validation as dv

ct = bt.ct
FILES = ("deferred_validation.py", "deferred_trials.py")
BASE = bt.pins
ORDERS = {1024:bt.OFFSETS[:1], 10240:bt.OFFSETS}


def pins():
    return BASE() | {name:ct.rd.sg.digest(ct.rd.HERE/name) for name in FILES}


def verify(root,n,labels):
    """Panel FP64 check with a single sequential read of each replay."""
    assert n%256==0 and n%512==0
    def path(name):
        p = root/name
        assert p.stat().st_size==4*n*n
        return p
    a,b = [np.memmap(path(f),mode="r",dtype="f4",shape=(n,n)) for f in "ab"]
    total = 0.0
    diff = dict.fromkeys(labels,0.0)
    worst = dict.fromkeys(labels,0.0)
    digests = {k:sha256() for k in labels}
    block = np.empty((256,n),dtype="f4")
    err = np.empty_like(block,dtype="f8")
    expected = np.empty_like(err)
    with ExitStack() as stack:
        streams = {k:stack.enter_context(path(k+".bin").open("rb")) for k in labels}
        for i in range(0,n,256):
            left = a[i:i+256].astype("f8")
            for j in range(0,n,512):
                expected[:,j:j+512] = left@b[:,j:j+512].astype("f8")
            np.square(expected,out=err)
            total += float(np.sum(err))
            for k in labels:
                if streams[k].readinto(block)!=block.nbytes:
                    raise IOError(("short read",k,i))
                digests[k].update(block)
                np.subtract(block,expected,out=err)
                np.abs(err,out=err)
                peak = float(np.max(err))
                if not math.isfinite(peak):
                    raise ArithmeticError(("nonfinite",k,i))
                worst[k] = max(worst[k],peak)
                np.square(err,out=err)
                diff[k] += float(np.sum(err))
    return {k:dict(entries=n*n,relative_frobenius=math.sqrt(diff[k]/total),
                   max_abs=worst[k],passed=math.sqrt(diff[k]/total)<ct.rd.sg.LIMIT,
                   sha256=digests[k].hexdigest()) for k in labels}


def run(n,seed):
    with (patch.multiple(bt.compact,specification=bt.specification,pins=pins),
          patch.object(ct,"COHORTS",{"basis":bt.LABELS}),
          patch.multiple(ct.cn,compile_driver=dv.compile_driver,driver_source=dv.driver_source),
          patch.object(ct.rd,"verify",verify),
          patch.object(ct.rd.tb,"pressure",bt.fc.pt.ready)):
        return bt.compact.observed(n,"basis",seed,n==1024)


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--size",type=int,choices=ORDERS,required=True)
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--directory",type=Path,required=True)
    args = ap.parse_args()
    n,seed = args.size,args.seed
    if not __debug__ or seed-n not in ORDERS[n]:
        ap.error("use the specified seeds and enable assertions")
    args.directory.mkdir(parents=True,exist_ok=True)
    dest = args.directory/f"basis-{n}-{seed}.json"
    tmp = dest.with_suffix(".partial")
    if dest.exists() or tmp.exists():
        ap.error("refusing to replace results")
    data = run(n,seed)
    with tmp.open("x") as stream:
        json.dump(data,stream,allow_nan=False,sort_keys=True,indent=2)
        stream.write("\n")
    dest.hardlink_to(tmp)
    tmp.unlink()
    for label,e in data["errors"].items():
        assert e["passed"] and e["sha256"]==data["warmup_hashes"][label]
        if n==1024 and label.startswith("r"):
            assert not e["max_abs"]
    assert data["measured_start_unix"] < data["measured_end_unix"]
    for a,b in (("rs","rs2"),("cyclic","c2")):
        assert data["errors"][a]==data["errors"][b]


if __name__=="__main__":
    main()
