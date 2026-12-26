"""Change data movement, keeping the 3990 bilinear forms of the CUDA D2 plan."""
import json
import re
import zipfile
from hashlib import sha256
from pathlib import Path
from itertools import accumulate

HERE = Path(__file__).resolve().parent
K = 512
Q = K*K
N = K*20
R = 3990
BATCHES = 29


def read():
    with zipfile.ZipFile(HERE.parent/"t-two-repro.pyz") as z:
        raw = {file:z.read("plans/10240/"+file) for file in
               ("d2.cu","hs2.cu","plan.json","cuda_trials.py")}
    plan = json.loads(raw["plan.json"])
    kernels = {part.split("(")[0]:part for part in
               raw["d2.cu"].decode().split('extern "C" __global__ void ')[1:]}
    counts = [step["gemm"][0] for step in plan["methods"]["d2"] if "gemm" in step]
    assert sum(counts) == R and len(counts) == BATCHES
    return raw,plan,kernels,counts


def packed(kernels,counts,side,cache,warps=16):
    """One CTA per (stripe, map), or cache all shared inputs per stripe."""
    offsets = list(accumulate(counts,initial=0))
    source=[]
    loads={}
    def address(m):
        index=loads.setdefault(m[0],len(loads))
        return f"s[{index}*32+lane]"
    for batch in range(BATCHES):
        text=kernels[f'map{side}_{batch}'].split("threadIdx.x;")[1].replace("uint j=(i/512)*10240+i%512;","").strip()[:-1]
        if cache:
            text=re.sub(r'(?:x\[j|cut\[i)\+\d+u\]',address,text)
            assert 'x[' not in text and 'cut[' not in text
        source.append(f'case {batch}: {{ float *y=dst+{offsets[batch]*Q}u;\n{text}\nbreak; }}')
    label='cache' if cache else 'pack'
    intro=['typedef unsigned int uint;',
           f'extern "C" __global__ void {label}{side}(const float* __restrict__ x, const float* __restrict__ cut, float* __restrict__ dst) {{']
    if cache:
        assert len(loads)==517
        intro += ['extern __shared__ volatile float s[];',
                  'uint lane=threadIdx.x%32, warp=threadIdx.x/32;',
                  'uint i=blockIdx.x*32+lane, j=(i/512)*10240+i%512;']
        for m in range(warps):
            intro.append(f'if(warp=={m}) {{')
            for name,idx in loads.items():
                if idx%warps==m:
                    intro.append(f's[{idx}*32+lane]={name};')
            intro.append('}')
        intro+=['__syncthreads();', f'\n#pragma unroll 1\nfor(uint b=warp;b<29;b+={warps}) {{']
    else:
        intro += ['uint b=blockIdx.x%29;',
                  'uint i=(blockIdx.x/29)*blockDim.x+threadIdx.x, j=(i/512)*10240+i%512;']
    if cache:
        intro[1]=intro[1].replace('void ',f'void __launch_bounds__({32*warps}) ')
    return '\n'.join(intro+['switch(b) {']+source+['} }' + (' }' if cache else '')])


def shared_recovery(kernels,counts,warps=16):
    """Combine 29 sets of partials on chip. Order of the FP32 atomic adds can vary."""
    lines=['typedef unsigned int uint;',
           'extern "C" __global__ void __launch_bounds__(512) sumtiles(const float* __restrict__ src,float* __restrict__ dst){',
           'extern __shared__ float s[];',
           'uint lane=threadIdx.x%32, warp=threadIdx.x/32, i=blockIdx.x*32+lane;',
           'for(uint j=threadIdx.x;j<487*32;j+=blockDim.x) s[j]=0;',
           '__syncthreads();', f'\n#pragma unroll 1\nfor(uint b=warp;b<29;b+={warps}) {{', 'switch(b) {']
    offset = 0
    positions=set()
    def write(m):
        idx,rem=divmod(int(m[1]),Q)
        assert not rem and 0<=idx<487
        positions.add(idx)
        return f"atomicAdd(s+{idx}*32+lane,{m[2]});"
    for batch in range(BATCHES):
        text=kernels[f'adj{batch}'].split("uint j=i;")[1].strip()[:-1]
        text=re.sub(r'y\[j\+(\d+)u\]\+?=([^;]+);',write,text)
        assert "y[" not in text
        lines.append(f'case {batch}: {{ const float *x=src+{offset*Q}u;\n{text}\nbreak; }}')
        offset+=counts[batch]
    assert len(positions)==487
    lines.extend(['} }','__syncthreads();','for(uint j=warp;j<487;j+=blockDim.x/32) dst[i+j*262144]=s[j*32+lane];','}'])
    return '\n'.join(lines)


def module(cp,src,name,shared=0):
    code=cp.RawModule(code=src,options=("--fmad=false",))
    fn=code.get_function(name)
    if shared:
        fn.max_dynamic_shared_size_bytes=shared
    print(name,fn.num_regs,fn.local_size_bytes,flush=True)
    return fn


def task(fn,blocks,size,args,shared=0):
    return lambda:fn((blocks,),(size,),args,shared_mem=shared)


def build(cp,mode,side,arrays,kernels,counts,block):
    a,b,c,p,x,y,z=arrays
    if mode=='sum':
        shared=487*32*4
        src=shared_recovery(kernels,counts)
        fn=module(cp,src,"sumtiles",shared)
        return task(fn,Q//32,512,(z,p),shared)
    cache=mode=='cache'
    src=packed(kernels,counts,side,cache)
    shared=517*32*4 if cache else 0
    fn=module(cp,src,f'{mode}{side}',shared)
    return task(fn,Q//32 if cache else Q*29//block,512 if cache else block,
                ((a,b)[side],c,(x,y)[side]),shared)


def setup(cp,raw,plan):
    pool={k:cp.empty(v//4,'f') for k,v in plan["buffers"].items()}
    arrays=tuple(pool[k] for k in ('a','b','out','tmp0'))+tuple(cp.empty((R,K,K),'f') for _ in range(3))
    a,b,c,p,x,y,z=arrays
    frozen=cp.RawModule(code=raw['d2.cu'].decode(),options=("--fmad=false",))
    steps=plan['methods']['d2']
    def launch(name,args):
        return task(frozen.get_function(name),Q//128,128,args)
    front=[launch('front0',(a,c)),launch('front1',(b,c))]
    old=[[],[],[]]
    offset=0
    for i in range(29):
        l,r,g,o=steps[2+4*i:6+4*i]
        batch=g['gemm'][0]
        for side,op in enumerate((l,r)):
            args=tuple(pool[name] for name in op['buffers'][:-1])+((x,y)[side][offset:],)
            old[side].append(launch(op['name'],args))
        old[2].append(launch(o['name'],(z[offset:],p)))
        offset+=batch
    finish=launch('finish',(p,c))
    return pool,arrays,front,old,finish


def sequence(tasks):
    def run():
        for f in tasks:
            f()
    return run


def measure(cp,fn):
    start,end=cp.cuda.Event(),cp.cuda.Event()
    start.record()
    fn()
    end.record()
    end.synchronize()
    return cp.cuda.get_elapsed_time(start,end)
