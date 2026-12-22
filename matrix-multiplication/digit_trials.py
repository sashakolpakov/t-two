"""Screen two tensor digits with the SAME fully prepacked data convention.

All clocks are for a batch of leaf products only. Each method consumes its
own input basis. The clocks exclude basis formation and external maps.
"""
from argparse import ArgumentParser
from hashlib import sha256
from statistics import median
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np

import square_digit as sq
import two_pass_digit as tp
import deferred_validation as dv
from cycle_trials import cn,cg,rd

LABELS = ("one","one2","raw","square","two","two2")
PACK = dict(one="base",one2="base",raw="base",square="ss",two="sa",two2="sa")
CASES = {512:32,1280:6}
SEED = 368706
FILES = ("digit_trials.py","square_digit.py","two_pass_digit.py","register_basis.py",
         "register_leaf.py","blocked_bench.py","cycle_native.py","native_runner.mm",
         "deferred_validation.py","cycle_trials.py","vendor_gemm.py","rank_duel.py")


def pins():
    return {name:rd.sg.digest(rd.HERE/name) for name in FILES}


def build(k,m):
    spec = {}
    for s in "xy":
        spec.update({s+p:s+p for p in set(PACK.values())})
    plan = dict(buffers=dict(a="a",b="b",out=4*m*k*k,**spec),methods={},
                order=rd.orders(LABELS,SEED+k,1),warmups=1)
    sources = {}
    for name in LABELS:
        unroll = 2 if name.endswith("2") else 1
        if name.startswith("one"):
            code,step = sq.rl.kernel(k,m,"s",2,2,unroll,4,2)
        elif name.startswith("two"):
            code,step = tp.kernel(k,m,unroll=unroll)
        else:
            code,step = sq.kernel(k,m,basis=name=="square")
        step.update(source=name+".metal",buffers=["x"+PACK[name],"y"+PACK[name],"out"])
        assert step["threads"]==32*m*(k//32)**2
        plan["methods"][name] = [step]
        sources[name+".metal"] = code
    return plan,sources


def pack(matrix,lanes):
    """Rearrange each 4x4 square of 8x8 matrix fragments in two digits."""
    t = len(matrix)//8
    tiles = matrix.reshape(t,8,t,8).transpose(0,2,1,3).reshape(t,t,64)[:,:,lanes]
    def layout(x):
        return x.reshape(t,t//2,2,32,2).swapaxes(2,3).copy()
    out = {"base":layout(tiles)}
    a = tiles.copy()
    a[0::2,1::2] += a[0::2,0::2]
    a[1::2,0::2] += a[1::2,1::2]
    high = a.reshape(t//4,2,2,t//4,2,2,64)
    high[:,0,:,:,1] += high[:,0,:,:,0]
    high[:,1,:,:,0] += high[:,1,:,:,1]
    out["ss"] = layout(a)
    high[:,1,:,:,1] += high[:,0,:,:,0]
    out["sa"] = layout(a)
    return out


def inputs(root,k,m,lanes):
    rng = np.random.default_rng(SEED+k)
    for side,buf in zip("ab","xy"):
        with (root/side).open("xb") as f:
            for _ in range(m):
                matrix = rng.standard_normal((k,k),dtype="f4")
                matrix.tofile(f)
                for p,v in pack(matrix,lanes).items():
                    with (root/(buf+p)).open("ab") as stream:
                        v.tofile(stream)

def verify(root,k,m,lanes,hashes):
    def read(name):
        return np.memmap(root/name,dtype="f4",mode="r",shape=(m,k,k))
    a,b = map(read,"ab")
    outputs = {name:read(name+".bin") for name in LABELS}
    for label in LABELS:
        assert hashes[label]==rd.sg.digest(root/(label+".bin"))
    inv,t = np.argsort(lanes),k//8
    errors = dict.fromkeys(LABELS,0.0)
    for i in range(m):
        expected = a[i].astype("f8")@b[i].astype("f8")
        denom = np.linalg.norm(expected)
        for name,value in outputs.items():
            raw = value[i].reshape(t,t,64)[:,:,inv]
            actual = raw.reshape(t,t,8,8).transpose(0,2,1,3).reshape(k,k)
            err = float(np.linalg.norm(actual-expected)/denom)
            assert 0<=err<2e-4
            errors[name] = max(err,errors[name])
    assert hashes["one"]==hashes["one2"] and hashes["two"]==hashes["two2"]
    return errors


def trial(k):
    m = CASES[k]
    src = pins()
    plan,sources = build(k,m)
    pool = 9*4*m*k*k
    cg.check_memory(pool)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        dv.compile_driver(root)
        layout = cn.check_layout(root)
        lanes = np.array([2*p+j for p in layout for j in range(2)])
        # Layout probe used a and b in this private temporary directory.
        for name in ("a","b"):
            (root/name).unlink()
        inputs(root,k,m,lanes)
        for path,code in sources.items():
            (root/path).write_text(code)
        (root/"plan.json").write_text(json.dumps(plan,sort_keys=True))
        digests = {s:rd.sg.digest(root/s) for s in (
            "native.mm","plan.json",*sources,*(x for x in plan["buffers"] if x!="out"))}
        free = cg.check_memory(pool)
        subprocess.run([str(root/"driver")],cwd=root,check=True)
        data = json.loads((root/"results.json").read_bytes())
        assert sum(data["buffer_bytes"].values())==pool
        assert data["order"]==plan["order"] and data["methods"]==plan["methods"]
        assert not data["metal_fast_math"]
        errors = verify(root,k,m,lanes,data["warmup_hashes"])
        assert src==pins()
        data.update(k=k,batch=m,seed=SEED+k,layout=layout,pins=src,files=digests,
                    max_relative_error=errors,free_pct_before=free,numpy=np.__version__)
        return data


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--side",required=True,type=int,choices=CASES)
    ap.add_argument("--directory",required=True,type=Path)
    a = ap.parse_args()
    dest = a.directory/f"digit-{a.side}.json"
    tmp = dest.with_suffix(".partial")
    if not __debug__ or dest.exists() or tmp.exists():
        ap.error("use assertions and a fresh directory")
    dest.parent.mkdir(exist_ok=True)
    d = trial(a.side)
    with tmp.open("x") as stream:
        json.dump(d,stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write("\n")
    dest.hardlink_to(tmp)
    tmp.unlink()
    for name,ts in d["samples_ms"].items():
        print(name,round(median(ts),3),d["max_relative_error"][name])
