"""Move the register leaf's fragment permutations through a pointwise cut."""
import re
from unittest.mock import patch
import seven_trials as st

pm,pt,ct = st.pm,st.pt,st.ct
RS,RG = st.RS,st.RG


def pull(code,n,inputs,output):
    k = n//16
    # Reuse the exact packed-to-logical addresses. The original matrix
    # has row pitch n whereas the products and cut buffers have pitch k.
    j = f"uint j=(i/{k})*{n}+i%{k};"
    def index(name):
        body = code.split(f"kernel void {name}(")[1].split("}")[0]
        return body.split("]]) {")[1].split("float u0=")[0].strip()
    a,c = index("map0_0"),index("adj0")
    assert a==index("map1_0") and code.count(a)==32 and code.count(c)==16

    def pitch(x):
        assert x.count(f")*{k}+tile%")==1
        return x.replace(f")*{k}+tile%",f")*{n}+tile%")

    def rewrite(m):
        name,body = m.groups()
        if inputs and name.startswith("front"):
            body = body.replace(j,pitch(a))
        if inputs and name.startswith("map"):
            body = body.replace(a,"").replace("x[j+","x[i+")
        if output and name.startswith("adj"):
            body = body.replace(c,"").replace("y[j+","y[i+")
        if output and name=="finish":
            body = body.replace(j,pitch(c))
        return "kernel void "+name+body+"}"
    out,count = re.subn(r"kernel void ((?:front|map|adj|finish)\w*)(\([^}]+)\}",rewrite,code)
    assert count==51
    assert out.count(j)==2*(not inputs)+(not output)
    return out


def method(label,n):
    if label=="plane_reg":
        return pm.build(n,register=True)
    if label not in VARIANTS:
        return pt.rt.method(n,label)
    inputs,output = VARIANTS[label]
    groups,layers,stats = st.seven()
    with patch.multiple(pm,layer=lambda i,layout:layers[i],
                        batches=lambda layout:groups,prices=lambda layout:stats.copy()):
        code,stages,space,s = pm.build(n,register=True)
    head,tag,tail = code.partition("kernel void front0")
    code = head + st.arrange(tag+tail,8,False)
    return pull(code,n,inputs,output),stages,space,s


def pins():
    return st.pins()|{"fragment_cut.py":ct.rd.sg.digest(ct.rd.HERE/"fragment_cut.py")}


VARIANTS = {"late":(False,False), "early":(True,False), "both":(True,True)}
COHORTS = {"profile":(RS,*VARIANTS),"fragments":(RS,RG,"fixed3",*VARIANTS)}


def specification(n,cohort,seed):
    labels = COHORTS[cohort]
    order = ct.rd.orders(labels,seed,1) if cohort!="profile" else [list(labels)]
    plan = dict(buffers=dict(a="a",b="b",out=4*n*n),order=order,methods={},warmups=1)
    pool,text,stats,blocks = {},{},{},{}
    for label in labels:
        code,stages,space,stats[label] = method(label,n)
        text[label+".metal"] = code
        for stage in stages:
            if "source" in stage:
                stage["source"] = label+".metal"
        if cohort=="profile":
            blocks[label] = ct.cn.instrument(stages)
        plan["methods"][label] = ct.cg.reserve(pool,space,stages)
    plan["buffers"].update(pool)
    return plan,text,stats,blocks


if __name__=="__main__":
    with patch.multiple(pt,COHORTS=COHORTS,LIFT=(*pt.LIFT,*VARIANTS),
                        pins=pins,specification=specification):
        pt.main()
