"""Reuse grouped D2 preparation and keep successive recovery updates in one thread."""
import argparse
from contextlib import chdir
from hashlib import sha256
import inspect
import json
from pathlib import Path
import re
from unittest.mock import patch
import zipfile
import pipeline as trial
import grouped_maps as maps

HERE = Path(__file__).resolve().parent
K = maps.K


def generate(plan, code):
    """Each thread owns one position in every tile. Keep the original addition order."""
    kernels = {part.split("(")[0]:part for part in code.split('extern "C" __global__ void ')[1:]}
    steps = plan["methods"]["d2"]
    parts = ["typedef unsigned int uint;"]
    updates = []
    for g,indices in enumerate(maps.GROUPS):
        parts.append(f'extern "C" __global__ void recover{g}(const float *src,float *dst) {{')
        parts.append("uint i=blockIdx.x*blockDim.x+threadIdx.x;")
        first,last = {},{}
        sequence = []
        offset = 0
        for i in indices:
            body = kernels[f"adj{i}"].split("uint j=i;")[1].rstrip()[:-1]
            sequence.append(f"{{const float *x=src+{offset*K*K}u;")
            offset += steps[4+4*i]["gemm"][0]
            for line in body.splitlines():
                match = re.fullmatch(r"\s*y\[j\+(\d+)u\](\+?=)(.*);",line)
                if match:
                    pos,op,expr = match.groups()
                    first.setdefault(pos,op)
                    assert pos not in last or op=="+="
                    last[pos] = len(sequence)
                    sequence.append((pos,op,expr))
                else:
                    assert "y[" not in line
                    sequence.append(line)
            sequence.append("}")
        assert offset==maps.BATCHES[g]
        parts.extend(f"float r{p};" for p in first)
        seen = set()
        for j,op in enumerate(sequence):
            if type(op) is str:
                parts.append(op)
                continue
            pos,sign,expr = op
            if pos not in seen and sign=="+=":
                parts.append(f"r{pos}=dst[i+{pos}u];")
            seen.add(pos)
            parts.append(f"r{pos}{sign}{expr};")
            if last[pos]==j:
                parts.append(f"dst[i+{pos}u]=r{pos};")
        updates.append(len(first))
        parts.append("}")
    assert updates==[360,360,407]
    return "\n".join(parts)


def metadata(source):
    return dict(recovery_sha256=sha256(source.encode()).hexdigest(),
                recovery_script=sha256(Path(__file__).read_bytes()).hexdigest(),
                recovery_stores=[360,360,407])


original_build = maps.build


def build(plan,pool,meta):
    from timing import cp
    original = original_build(plan,pool,meta)
    tasks = inspect.getclosurevars(original).nonlocals["calls"]
    source = generate(plan,Path("d2.cu").read_text())
    module = cp.RawModule(code=source,options=("--fmad=false",))
    meta.update(metadata(source))
    calls = tasks[:2]
    start = 2
    attrs = []
    for g,indices in enumerate(maps.GROUPS):
        calls.extend(tasks[start:start+3])
        z = calls[-1][2]["out"]
        assert z.shape == (maps.BATCHES[g],K,K)
        fn = module.get_function(f"recover{g}")
        attrs.append([int(fn.num_regs),int(fn.local_size_bytes)])
        calls.append((fn,((K*K//128,),(128,),(z,pool["tmp0"])),{}))
        start += 3+len(indices)
    assert start==len(tasks)-1
    calls.append(tasks[-1])
    meta.update(recovery_regs_local=attrs)
    print("Registers and local bytes",attrs,flush=True)

    def run():
        for fn,args,kw in calls:
            fn(*args,**kw)
    return run


def check(file):
    trial.check(file)
    record = json.loads(file.read_bytes())
    with zipfile.ZipFile(HERE.parent/"t-two-repro.pyz") as archive:
        read = lambda name:archive.read("plans/10240/"+name)
        source = generate(json.loads(read("plan.json")),read("d2.cu").decode())
    assert all(record[name]==value for name,value in metadata(source).items())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output",type=Path)
    mode.add_argument("--check",type=Path)
    parser.add_argument("--plan",type=Path)
    args=parser.parse_args()
    if not __debug__ or (args.output and (args.output.exists() or not args.plan)):
        parser.error("enable assertions, supply --plan and a new output path")
    with patch.object(trial.pair.sm,"TOLERANCE",trial.LIMIT):
        if args.check:
            check(args.check)
        else:
            folder,output=args.plan.resolve(),args.output.resolve()
            with chdir(folder), patch.object(maps,"build",build):
                trial.run(folder,output,"hs2","grouped")
