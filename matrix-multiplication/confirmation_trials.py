"""Run the two fixed winners on three previously unused Gaussian pairs."""
import json
from unittest.mock import patch
import half_trials as h

N = 10240
SEEDS = (20261222,20261223,20261224)
LABELS = ("hs2","d2")
ROOT = h.ROOT/"confirmation-trials"
ct = h.ct


def pins():
    return h.pins() | {"confirmation_trials.py":ct.rd.sg.digest(h.ROOT/"confirmation_trials.py")}


def specification(n,cohort,seed):
    assert n==N and cohort=="confirmation" and seed in SEEDS
    with patch.object(h,"LABELS",LABELS):
        result = h.specification(n,cohort,seed)
    result[0]["order"] = ct.rd.orders(LABELS,seed,4)
    return result


def validate(d,seed):
    assert (d["n"],d["seed"],d["cohort"])==(N,seed,"confirmation")
    assert d["sources"]==pins() and tuple(d["labels"])==LABELS
    assert d["order"]==ct.rd.orders(LABELS,seed,4)
    for name in LABELS:
        e = d["errors"][name]
        assert e["passed"] and e["entries"]==N*N and e["sha256"]==d["warmup_hashes"][name]
        assert len(d["samples_ms"][name])==8


def run(seed):
    ROOT.mkdir(exist_ok=True)
    path = ROOT/f"confirmation-{N}-{seed}.json"
    if path.exists():
        validate(json.loads(path.read_text()),seed)
        return
    engine = h.dt.st.dt
    with (patch.multiple(engine.bt.compact,specification=specification,pins=pins),
          patch.object(ct,"COHORTS",{"confirmation":LABELS}),
          patch.multiple(ct.cn,compile_driver=engine.dv.compile_driver,driver_source=engine.dv.driver_source),
          patch.object(ct.rd,"verify",engine.verify),
          patch.object(ct.rd.tb,"pressure",engine.bt.fc.pt.ready)):
        d = engine.bt.compact.observed(N,"confirmation",seed,False)
    validate(d,seed)
    with path.open("x") as f:
        json.dump(d,f,allow_nan=False,sort_keys=True,indent=2)
        f.write("\n")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    for seed in SEEDS:
        run(seed)
