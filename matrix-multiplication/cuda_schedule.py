"""Export the 10240 confirmation maps for row-major FP32 cuBLAS leaves."""
import argparse
import json
from pathlib import Path
import re

import confirmation_trials as trial

N = 10240


def linear(src, name, side):
    match = re.search(r"kernel void "+name+r"\((.*?)uint (?:idx|i) \[\[thread_position_in_grid\]\]\) \{([^{}]*)\}",src,re.S)
    if not match:
        raise ValueError(name)
    args,body = match.groups()
    # Convert the two-lane Strassen addresses to individual floats.
    if side==1280:
        args = args.replace("float2","float").replace("constant uint *base","uint base")
        body = body.replace("float2","float").replace("base[0]","base")
        body,count = re.subn(r"    uint p=.*?uint zidx=.*?;", "    uint j=(i/1280)*10240+i%1280;", body, flags=re.S)
        assert count==1
        body=re.sub(r"\[\((?:zidx|i)\+(\d+)u\)/2\]",r"[i+\1u]",body)
        body=re.sub(r"\[j\+(\d+)u\]",lambda m:f"[j+{2*int(m[1])}u]",body)
    elif name.startswith("adj"):
        body,count=re.subn(r"    uint tile=.*?uint j=.*?;", "    uint j=i;",body,flags=re.S)
        assert count==1
    elif "pair_pos" in body:
        body,count=re.subn(r"    uint p=.*?uint j=.*?;", "    uint j=(i/512)*10240+i%512;",body,flags=re.S)
        assert count==1
    assert not any(s in body for s in ("pair_pos","tile","idx","float2"))
    return args.replace("device ","").strip().rstrip(","),body


def export(root):
    plan,sources,_,_=trial.specification(N,"confirmation",trial.SEEDS[0])
    plan["buffers"].update(a=N*N*4,b=N*N*4)
    root.mkdir(exist_ok=True,parents=True)
    for method,steps in plan["methods"].items():
        src=sources[method+".metal"]
        side=1280 if method=="hs2" else 512
        kernels={}
        total=0
        for step in steps:
            name=step["name"]
            del step["source"]
            if name=="leaf":
                rows=640 if side==1280 else 512
                count,rem=divmod(step.pop("threads")*32,rows*side)
                assert not rem
                total+=count
                step["gemm"]=[count,rows,side]
                continue
            if side==1280:
                step["threads"]*=2
                if "params" in step:
                    step["params"]=[2*step["params"][0]]
            assert step["threads"]%128==0
            if name not in kernels:
                args,body=linear(src,name,side)
                kernels[name]=f'extern "C" __global__ void {name}({args}) {{\n    uint i=blockIdx.x*blockDim.x+threadIdx.x;{body}}}\n'
        assert total==(2*343 if method=="hs2" else 3990)
        (root/(method+".cu")).write_text("typedef unsigned int uint;\n"+"\n".join(kernels.values()))
    (root/"plan.json").write_text(json.dumps(plan,sort_keys=True))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    export(parser.parse_args().directory)
