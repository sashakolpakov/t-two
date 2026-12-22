"""Move a register Strassen input basis through the outer matrix tensor.

Fresh, complete FP32 products. Existing schedules and results stay pinned.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import re
from unittest.mock import patch

import compact_trials as compact
import fragment_cut as fc
import live_maps
import register_basis as rb

ct = fc.ct
LABELS = ("rs","rs2","rsb","rg2","cyclic","c2","cf","cb")
ORDERS = (1024,8192)
OFFSETS = (176821,516739,883211)
old_pins = compact.pins


def pins():
    return old_pins() | {name:ct.rd.sg.digest(ct.rd.HERE/name)
                         for name in ("basis_trials.py","register_basis.py","live_maps.py")}


def front_basis(code,k,n):
    """Apply the horizontal sums to the raw blocks in fragment order."""
    tag = r"(kernel void front[01]\([^{}]*\{)([^{}]*)\}"
    pattern = r"    float u(\d+)=([xab]\[j\+\d+u\]);"

    def rewrite(m):
        head,body = m.groups()
        assert "uint i [[thread_position_in_grid]]" in head
        def load(item):
            idx,addr = item.groups()
            return (f"    float basis{idx}={addr};\n"
                    f"    float sum{idx}=basis{idx}+simd_shuffle_xor(basis{idx},ushort(2));\n"
                    f"    float u{idx}=offDiag ? sum{idx} : basis{idx};")
        body,count = re.subn(pattern,load,body)
        assert count==(n//k)**2
        return head+f"\n    bool offDiag=(((i/{8*k}u)^(i/2u))&1u)!=0u;"+body+"}"

    result,num = re.subn(tag,rewrite,code)
    assert num==2
    return result


def method(n,label):
    assert label in LABELS and n in (1024,8192,10240)
    control = label.startswith("r")
    if control:
        variant = {"rs":fc.RS,"rg2":"gs22242"}.get(label,"ss22242")
        code,plan,space,stats = fc.method(variant,n)
    else:
        code,plan,space,stats = (compact.method(n,"wide_reg") if n==10240
                                  else fc.method("early",n))
        if label!="cyclic":
            assert code.count("#pragma unroll 1\n")==1
            code = live_maps.reorder(code.replace("#pragma unroll 1\n",
                                                   "#pragma unroll 2\n"),ahead=8)
    h,rank = stats["leaf"],stats["tiles"]//7
    k = 2*h
    stats["basis_adds"] = 0
    if label in ("rsb","cb","cf"):
        old,_ = rb.rl.kernel(k,1,"s",2,2,2,4,2)
        new,_ = rb.kernel(k,1,unroll=2)
        assert code.startswith(old)
        code = new + code[len(old):]
        if label=="cf":
            code = front_basis(code,k,n)
            adds = 2*n*n
        else:
            code = rb.pack(code,k,control)
            adds = 2*rank*k*k
        previous = stats["inner_maps"]
        assert previous==rank*h*h*(10*(k//32)+8)
        stats["inner_maps"] = rank*h*h*(6*(k//32)+8)
        stats["basis_adds"] = adds
        stats["total"] += stats["inner_maps"] + adds - previous
    return code,plan,space,stats


def specification(n,cohort,seed):
    assert cohort=="basis"
    order = ct.rd.orders(LABELS,seed,1)
    plan = dict(buffers=dict(a="a",b="b",out=4*n*n),order=order,methods={},warmups=1)
    pool,text,stats = {},{},{}
    for label in LABELS:
        code,stages,space,stats[label] = method(n,label)
        text[label+".metal"] = code
        for stage in stages:
            stage["source"] = label+".metal"
        plan["methods"][label] = ct.cg.reserve(pool,space,stages)
    plan["buffers"].update(pool)
    assert sum(pool.values())+12*n*n=={1024:2037*2**14,8192:2037*2**20,
                                       10240:2602*2**20}[n]
    return plan,text,stats,{}


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--size",type=int,choices=(*ORDERS,10240),required=True)
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--directory",type=Path,required=True)
    args = ap.parse_args()
    if not __debug__:
        ap.error("enable assertions")
    n,seed = args.size,args.seed
    args.directory.mkdir(exist_ok=True,parents=True)
    path = args.directory/f"basis-{n}-{seed}.json"
    tmp = path.with_suffix(".partial")
    if path.exists() or tmp.exists():
        ap.error("a record already exists")
    with (patch.multiple(compact,specification=specification,pins=pins),
          patch.object(ct,"COHORTS",{"basis":LABELS}),
          patch.object(ct.rd.tb,"pressure",fc.pt.ready)):
        data = compact.observed(n,"basis",seed,n==1024)
    with tmp.open("x") as stream:
        json.dump(data,stream,allow_nan=False,indent=2,sort_keys=True)
        stream.write("\n")
    path.hardlink_to(tmp)
    tmp.unlink()
    for key,result in data["errors"].items():
        assert result["passed"]
        if n==1024 and key.startswith("r"):
            assert not result["max_abs"]
    for a,b in (("rs","rs2"),("cyclic","c2")):
        assert data["errors"][a]["sha256"]==data["errors"][b]["sha256"]


if __name__=="__main__":
    main()
