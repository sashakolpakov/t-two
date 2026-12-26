"""Interleave neighboring D2 maps for L2 locality and concatenate batches for cuBLAS."""
from hashlib import sha256
import json
from pathlib import Path
import re
import zipfile

K = 512
BATCHES = (1440,1360,1190)
GROUPS = (range(10),range(10,20),range(20,29))
BLOCK = 128


def generate(plan, source):
    """Keep every scalar expression. Only dispatch and destination offsets change."""
    kernels = {part.split("(")[0]:part for part in source.split('extern "C" __global__ void ')[1:]}
    result = ["typedef unsigned int uint;"]
    steps = plan["methods"]["d2"]
    for group,indices in enumerate(GROUPS):
        for side in range(2):
            name = f"pack_{group}_{side}"
            result.extend([f'extern "C" __global__ void {name}(const float *x,const float *cut,float *dst) {{',
                           f"uint i=(blockIdx.x/{len(indices)})*blockDim.x+threadIdx.x;",
                           f"switch(blockIdx.x%{len(indices)}) {{"])
            offset = 0
            for case,i in enumerate(indices):
                original = kernels[f"map{side}_{i}"]
                tag = "uint i=blockIdx.x*blockDim.x+threadIdx.x;"
                assert original.count(tag)==1 and original.rstrip().endswith("}")
                body = original.split(tag)[1].rstrip()[:-1]
                batch,m,k = steps[4+4*i]["gemm"]
                assert m==k==K
                stores = [int(t) for t in re.findall(r'y\[i\+(\d+)u\]=',body)]
                assert sorted(stores) == [j*K*K for j in range(batch)]
                result.extend([f"case {case}: {{ float *y=dst+{offset*K*K}u;", body, "return; }"])
                offset += batch
            assert offset == BATCHES[group]
            result.append("} }")
    return "\n".join(result)


def metadata(source):
    return dict(generator=sha256(Path(__file__).read_bytes()).hexdigest(),
                generated_sha256=sha256(source.encode()).hexdigest(), batches=list(BATCHES),
                block=BLOCK, extra_bytes=3*max(BATCHES)*K*K*4)


def build(plan,pool,meta):
    from timing import cp
    source = generate(plan,Path("d2.cu").read_text())
    meta.update(metadata(source))
    packed = cp.RawModule(code=source,options=("--fmad=false",))
    frozen = cp.RawModule(code=Path("d2.cu").read_text(),options=("--fmad=false",))
    x,y,z = [cp.empty((max(BATCHES),K,K),dtype="f4") for _ in range(3)]
    calls = []
    steps = plan["methods"]["d2"]

    def launch(module,name,args,scale=1):
        kernel = module.get_function(name)
        calls.append((kernel,((scale*K*K//BLOCK,),(BLOCK,),tuple(args)),{}))

    for step in steps[:2]:
        launch(frozen,step["name"],[pool[k] for k in step["buffers"]])
    for group,indices in enumerate(GROUPS):
        for side,(label,dest) in enumerate((("a",x),("b",y))):
            launch(packed,f"pack_{group}_{side}",[pool[label],pool["out"],dest],len(indices))
        size = BATCHES[group]
        calls.append((cp.matmul,(x[:size],y[:size]),dict(out=z[:size])))
        offset = 0
        for i in indices:
            batch = steps[4+4*i]["gemm"][0]
            launch(frozen,f"adj{i}",[z[offset:offset+batch],pool["tmp0"]])
            offset += batch
        assert offset == size
    launch(frozen,"finish",[pool["tmp0"],pool["out"]])

    def run():
        for fn,args,kw in calls:
            fn(*args,**kw)
    return run


def check(record):
    with zipfile.ZipFile(Path(__file__).resolve().parents[1]/"t-two-repro.pyz") as archive:
        read = lambda name:archive.read("plans/10240/"+name)
        assert all(sha256(read(name)).hexdigest()==digest for name,digest in record["sources"].items())
        source = generate(json.loads(read("plan.json")),read("d2.cu").decode())
    assert all(record[key]==val for key,val in metadata(source).items())
