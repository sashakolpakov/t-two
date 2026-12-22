"""Reconstruct prepacked leaf trials and verify both tensor squares on the CPU."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import median

import numpy as np
import digit_trials as dt
import square_digit as sq
import two_pass_digit as tp


def digest(text):
    return sha256(text.encode()).hexdigest()


def symbols():
    cells = list(product(range(4), repeat=2))
    def unit(r,c):
        return {p:int((sq.row(*p),sq.col(*p))==(r,c)) for p in cells}
    for basis in (False,True):
        u,v = [[sq.expand(sq.transform(x) if basis else x,side,basis)
                for x in (unit(*p) for p in cells)] for side in range(2)]
        for i,(r,h) in enumerate(cells):
            for j,(t,c) in enumerate(cells):
                expected = unit(r,c) if h==t else unit(-1,-1)
                assert sq.close({p:u[i][p]*v[j][p] for p in u[i]})==expected
        for stream in (False,True):
            src,_ = sq.kernel(512,1,basis=basis,stream=stream)
            assert src.count("mac(p")==49 and src.count("float2 p")==49
            assert src.count("float2 w")==(66 if basis else 110)+82
    tp.check()


def replay(k,m):
    d = json.loads((Path(__file__).parent/"digit-trials"/f"digit-{k}.json").read_bytes())
    assert (d["device"],d["k"],d["batch"],d["seed"])==("Apple M5",k,m,dt.SEED+k)
    assert d["pins"]==dt.pins()
    assert d["layout"]==[(i&17)|((i&6)<<1)|((i&8)>>2) for i in range(32)]
    assert not d["metal_fast_math"] and d["warmups"]==1
    plan,sources = dt.build(k,m)
    assert d["order"]==plan["order"] and d["methods"]==plan["methods"]
    assert len(d["order"])==len(dt.LABELS)
    for row in [*d["order"],*zip(*d["order"],strict=True)]:
        assert Counter(row)==Counter(dt.LABELS)
    assert len({(a,b) for row in d["order"] for a,b in zip(row,row[1:])})==30
    assert d["buffer_bytes"]=={p:4*k*k*m for p in plan["buffers"]}
    hashes = {"native.mm":digest(dt.dv.driver_source()),
              "plan.json":digest(json.dumps(plan,sort_keys=True))}
    hashes.update({f:digest(s) for f,s in sources.items()})
    rng = np.random.default_rng(d["seed"])
    lanes = np.array([2*p+j for p in d["layout"] for j in range(2)])
    for name,side in zip("ab","xy"):
        items = {s:sha256() for s in (name,side+"base",side+"ss",side+"sa")}
        for _ in range(m):
            a = rng.standard_normal((k,k),dtype="f4")
            items[name].update(a)
            for mode,buffer in dt.pack(a,lanes).items():
                items[side+mode].update(buffer)
        hashes.update({f:o.hexdigest() for f,o in items.items()})
    assert hashes==d["files"]
    for one,two in (("one","one2"),("two","two2")):
        assert d["warmup_hashes"][one]==d["warmup_hashes"][two]
    for s in dt.LABELS:
        e = d["max_relative_error"][s]
        assert 0<e<2e-4
        t = d["samples_ms"][s]
        assert len(t)==6 and all(x>0 for x in t)
        print(k,s,round(median(t),5),format(e,".5g"))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    symbols()
    for k,m in dt.CASES.items():
        replay(k,m)
