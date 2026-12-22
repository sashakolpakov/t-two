"""Exercise the exported FP32 maps at selected block positions on the CPU."""
import ctypes as ct
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import cuda_schedule as cs


def check(root, method, plan):
    side = 1280 if method == "hs2" else 512
    n = cs.N
    count = n//side
    # The maps are pointwise. Feed a scalar block product through each
    # selected tile coordinate, including both boundaries of each strip.
    shim = """
    #define __global__
    typedef unsigned int uint;
    struct dim { uint x; } blockIdx, blockDim, threadIdx;
    extern "C" void position(uint i) {threadIdx.x=i;}
    """
    lib = root/(method+".so")
    subprocess.run(["c++","-x","c++","-shared","-fPIC","-ffp-contract=off",
                    "-o",str(lib),"-"],input=shim+(root/(method+".cu")).read_text(),
                   text=True,check=True)
    mod = ct.CDLL(str(lib))
    mem = {k:np.zeros(size//4,dtype="f4") for k,size in plan["buffers"].items()}
    rng = np.random.default_rng(712309)
    rows = 640 if method=="hs2" else side
    for pos in (0,rows*side-1,13*side+31):
        i,j = divmod(pos,side)
        ix = np.arange(count)*side
        def index(r):
            return (ix[:,None]+r)*n+ix+j
        b = rng.standard_normal((count,count),dtype="f4")
        mem["b"][index(i)] = b
        expected = {}
        for row in range(i,side,rows):
            a = rng.standard_normal((count,count),dtype="f4")
            mem["a"][index(row)] = a
            expected[row] = a.astype("f8")@b.astype("f8")
        mod.position(pos)
        for step in plan["methods"][method]:
            arrays = [mem[k] for k in step["buffers"]]
            if "gemm" in step:
                batch,m,k = step["gemm"]
                x,y,z = arrays
                dst = np.arange(batch)*m*k+pos
                z[dst] = x[dst]*y[np.arange(batch)*k*k+pos]
            else:
                fn = getattr(mod,step["name"])
                fn.restype = None
                fn(*(ct.c_void_p(x.ctypes.data) for x in arrays),*step.get("params",[]))
        for row,ref in expected.items():
            actual = mem["out"][index(row)]
            error = np.linalg.norm(actual-ref)/np.linalg.norm(ref)
            assert error<2e-4,(method,row,error)
    print(method,"pointwise map checks passed")


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cs.export(root)
        plan = json.loads((root/"plan.json").read_text())
        for name in plan["methods"]:
            check(root,name,plan)
