"""Seven cyclic shifts of two templates. Use the previous Metal emitter unchanged."""
from functools import cache
import re
from unittest.mock import patch

import affine_planes as ap
import plane_incidence as pi
import plane_trials as pt
import irregular_cut as ic

ct,pm = pt.ct,pt.pm
RS,RG = pt.RS,pt.RG


@cache
def seven(irregular=False):
    # Specialize the pinned generator during single-threaded source generation.
    # Bypass its normal layout cache and leave the previous experiment intact.
    groups = ic.batches() if irregular else pi.batches()
    with patch.object(ap,"batches",lambda layout:groups):
        layers = [ap.layer.__wrapped__(i) for i in range(3)]
    read = lambda slot,layout: layers[slot]
    with patch.object(ap,"layer",read):
        stats = ap.prices()
    assert stats["map_words"]==(12948 if irregular else 13044) and stats["linear"]==16457
    assert stats["widths"]==[(ic.WIDTHS if irregular else 7*[92,68])+[55,55]]*3
    return groups,layers,stats


def source(n,irregular=False):
    groups,layers,stats = seven(irregular)
    with patch.multiple(pm,layer=lambda i,layout:layers[i],
                        batches=lambda layout:groups,prices=lambda layout:stats.copy()):
        return pm.build(n)


def prefetch(body,lead):
    """Advance at most lead independent loads on the two input maps."""
    if not lead:
        return body
    lines = body.splitlines()
    addr = [x for x in lines if "=x[" in x]
    assert len(addr)==256 and 0<lead<256
    out = []
    issued = needed = 0
    for x in lines:
        if "=x[" not in x:
            out.append(x)
            continue
        needed += 1
        while issued<min(needed+lead,256):
            out.append(addr[issued])
            issued += 1
    assert sorted(lines)==sorted(out)
    return "\n".join(out)+"\n"


def delayed(body):
    """Keep each store in place relative to the other stores. Compute its
    dependencies once, left to right, just before the first use."""
    header,defs,stores = [],{},[]
    for line in body.splitlines():
        s = line.strip()
        if s.startswith("float "):
            lhs = s[6:].split("=")[0]
            assert lhs not in defs
            defs[lhs] = line
        elif s.startswith("y["):
            stores.append(line)
        else:
            assert not defs and not stores
            header.append(line)
    out = header.copy()
    def emit(line):
        for key in re.findall(r"\b[uw]\d+\b",line.split("=")[1]):
            if key in defs:
                emit(defs.pop(key))
        out.append(line)
    for line in stores:
        emit(line)
    assert not defs and sorted(body.splitlines())==sorted(out)
    return "\n".join(out)+"\n"


def arrange(code,lead,delay):
    if not lead and not delay:
        return code
    def rewrite(m):
        name,body = m.groups()
        if name.startswith("front"):
            body = prefetch(body,lead)
        elif delay:
            body = delayed(body)
        return "kernel void "+name+body+"}"
    result,num = re.subn(r"kernel void (\w+)(\([^}]+)\}",rewrite,code)
    assert num==51
    return result


base_pins = pt.pins


def pins():
    return base_pins()|{name:ct.rd.sg.digest(ct.rd.HERE/name)
                      for name in ("plane_incidence.py","irregular_cut.py","seven_trials.py")}


# irregular schedule, number of input loads to advance, delay other maps
VARIANTS = {"seven":(False,0,False), "ahead":(False,8,False),
            "irregular":(True,8,False), "delayed":(True,8,True)}
COHORTS = {"cyclic":(RS,RG,"fixed3","incident",*VARIANTS)}


def specification(n,cohort,seed):
    labels = COHORTS[cohort]
    order = ct.rd.orders(labels,seed,1)
    plan = dict(buffers=dict(a="a",b="b",out=4*n*n),order=order,methods={},warmups=1)
    pool,text,stats,blocks = {},{},{},{}
    for label in labels:
        if label in VARIANTS:
            irregular,lead,delay = VARIANTS[label]
            code,stages,space,stats[label] = source(n,irregular)
            code = arrange(code,lead,delay)
        elif label=="incident":
            code,stages,space,stats[label] = pm.build(n)
        else:
            code,stages,space,stats[label] = pt.rt.method(n,label)
        text[label+".metal"] = code
        for stage in stages:
            if "source" in stage:
                stage["source"] = label+".metal"
        plan["methods"][label] = ct.cg.reserve(pool,space,stages)
    plan["buffers"].update(pool)
    return plan,text,stats,blocks


if __name__=="__main__":
    with patch.multiple(pt,COHORTS=COHORTS,LIFT=(*pt.LIFT,*VARIANTS),
                        pins=pins,specification=specification):
        pt.main()
