"""Separate command-buffer intervals for the stages of one full nine-grid call."""
import json
from unittest.mock import patch

import nine_trials as tr

ct = tr.ct
ROOT = tr.HERE/"nine-profile"


def group(step):
    name = step["name"]
    if name.startswith("star"):
        return "input_sums"
    if name=="grid_product":
        return "point_kernel"
    if name.startswith(("project","merge")):
        return "output_sums"
    return "axes_io"


def specification(n,cohort,seed):
    assert cohort=="profile"
    source,steps,space,info = tr.nm.build(*tr.SIZES[n])
    with patch.object(ct.cn,"group_name",group):
        blocks = ct.cn.instrument(steps)
    plan = dict(buffers=dict(a="a",b="b",out=4*n*n,**space),
                methods=dict(nine=steps),order=[["nine"]],warmups=1)
    return plan,{"nine.metal":source},{"nine":info},{"nine":blocks}


def pins():
    return tr.pins() | {"nine_profile.py":ct.rd.sg.digest(tr.HERE/"nine_profile.py")}


def run(n):
    seed = tr.SEEDS[0]
    ROOT.mkdir(exist_ok=True)
    path = ROOT/f"profile-{n}-{seed}.json"
    ref = json.loads((tr.ROOT/f"nine-{n}-{seed}.json").read_text())
    tr.validate(ref,n,seed)
    if path.exists():
        d = json.loads(path.read_text())
    else:
        with (patch.multiple(ct,COHORTS={"profile":("nine",)},specification=specification,
                             hashes=pins,panels=tr.panels),
              patch.object(ct.rd.tb,"pressure",tr.compact.wt.pt.ready)):
            d = ct.execute(n,"profile",seed,False)
    assert d["sources"]==pins() and d["inputs"]==ref["inputs"]
    assert d["shaders"]["nine.metal"]==ref["shaders"]["nine.metal"]
    assert d["errors"]["nine"]["sha256"]==ref["warmup_hashes"]["nine"]
    assert d["errors"]["nine"]["passed"]
    print(n,d["profile"]["nine"]["group_ms"],flush=True)
    if not path.exists():
        with path.open("x") as f:
            json.dump(d,f,allow_nan=False,sort_keys=True,indent=2)
            f.write("\n")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    for n in (1536,3072):
        run(n)
