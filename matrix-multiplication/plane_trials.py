"""Paired complete M5 trials. No independent timing of the maps in paired rounds."""
import register_trials as rt
import cycle_trials as ct
import plane_metal as pm
import time

RS,RG = "ss22142","gs22142"
COHORTS = {
    "main":("fixed3",RS,RG,"s4","incident","plane_reg"),
    "layout":(RS,"contiguous","incident","framed"),
    "profile":("buffered","incident",RS),
    "pilot":("fixed3",RS,"planes","framed"),
    "smoke":("planes","framed","plane_reg","incident"),
    "leaf":("fixed3",RS,"incident","plane_reg"),
}
LIFT = ("planes","contiguous","framed","plane_reg","buffered","incident")


def pins():
    deps = ("plane_trials.py","plane_metal.py","affine_planes.py",
            "lift_moments.py","shear_potential.py","zero_section.py",
            "preweighted_boundary.py","path_shear.py","shared_lift.py",
            "center_origin.py","practical_bases.py")
    return rt.pins()|{k:ct.rd.sg.digest(ct.rd.HERE/k) for k in deps}


def standard4(n):
    """Use disjoint halves of a single oversize pool buffer for S4's inputs."""
    code,stages,space,stats = rt.method(n,"s4")
    pre,tag,post = code.partition("kernel void outer0")
    offset = n*n//4
    assert tag and pre.count("b[j+")==192 and post.count("r[id]=")==7
    assert pre.count("device const float *b,")==post.count("device float *r,")==7
    pre = pre.replace("b[j+",f"a[{offset}u+j+").replace("device const float *b,","")
    post = post.replace("r[id]=",f"l[{offset}u+id]=").replace("device float *r,","")
    assert space["am"]==space["bp"]==4*offset
    space["am"] += space.pop("bp")
    for s in stages:
        s["buffers"] = [v for v in s["buffers"] if v!="bp"]
    return pre+tag+post,stages,space,stats


def specification(n,cohort,seed):
    labels = COHORTS[cohort]
    order = ct.rd.orders(labels,seed,1) if cohort!="profile" else [list(labels)]
    plan = dict(buffers=dict(a="a",b="b",out=4*n*n),order=order,methods={},warmups=1)
    pool,text,stats,blocks = {},{},{},{}
    for label in labels:
        code,stages,space,stats[label] = (
            pm.build(n,label if label in ("planes","contiguous") else "incident",
                     label=="plane_reg",label=="framed",label!="buffered") if label in LIFT else
            standard4(n) if label=="s4" else rt.method(n,label))
        if code:
            text[label+".metal"] = code
        for stage in stages:
            if "source" in stage:
                stage["source"] = label+".metal"
        if cohort=="profile":
            blocks[label] = ct.cn.instrument(stages)
        plan["methods"][label] = ct.cg.reserve(pool,space,stages)
    plan["buffers"].update(pool)
    return plan,text,stats,blocks


def ready():
    # The driver has exited before the reference check. Retain its files
    # without any live Metal allocations until normal pressure returns.
    for _ in range(90):
        try:
            pressure_check()
            return
        except RuntimeError as exc:
            if str(exc)!="memory pressure elevated":
                raise
            time.sleep(2)
    pressure_check()


pressure_check = ct.rd.tb.pressure


def main():
    ap = ct.ArgumentParser(description=__doc__)
    ap.add_argument("--size",type=int,choices=(512,2048,4096,6144,8192),required=True)
    ap.add_argument("--cohort",choices=COHORTS,required=True)
    ap.add_argument("--directory",type=ct.Path,required=True)
    ap.add_argument("--seed",type=int,required=True)
    a = ap.parse_args()
    if not __debug__:
        ap.error("assertions required")
    n = a.size
    a.directory.mkdir(exist_ok=True,parents=True)
    record = a.directory/f"{a.cohort}-{n}-{a.seed}.json"
    if record.exists():
        ap.error("record already exists")
    ct.rd.tb.pressure = ready
    ready()
    ct.specification,ct.hashes,ct.COHORTS = specification,pins,COHORTS
    d = ct.execute(n,a.cohort,a.seed,n==512)
    tmp = record.with_suffix(".partial")
    with tmp.open("x") as stream:
        ct.json.dump(d,stream,sort_keys=True,indent=2,allow_nan=False)
        stream.write("\n")
    record.hardlink_to(tmp)
    tmp.unlink()
    # Non-dyadic constants in the lift round even for the ternary fixture.
    for name,r in d["errors"].items():
        assert r["passed"] and (n>512 or name in LIFT or not r["max_abs"])


if __name__=="__main__":
    main()
