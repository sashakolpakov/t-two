"""CPU-only checks of signed_fused.py. Run python3 -B -S test_signed_fused.py.

Simulate every thread up to the sole shared-memory barrier, then every
thread after it. Compile the actual generated expressions and captured
launch list with an integer scalar that counts additions and products.
"""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import signed_fused as sf
from test_signed import Array, Capture, HEADER, NP


def capture(size,depth):
    cp = Capture()
    arrays = [Array(label,(1,size,size)) for label in "abc"]
    run, amount = sf.build(cp,NP,*arrays,[[(0,0,0)]],depth)
    run()
    assert amount == 4*cp.count <= sf.CAP
    for k,call in enumerate(cp.calls):
        if "fused(" in call:
            # Capture in test_signed.py emits serial CUDA thread loops.
            # Add a pass loop inside each CTA and before its thread loop.
            cp.calls[k] = call.replace("for(threadIdx", "for(phase=0;phase<2;++phase) for(threadIdx")
    return cp


def fixture(index, size, depth, streamed=False):
    if streamed:
        # Force a depth-first prefix in a manageable integer fixture.
        with patch.object(sf,"CAP",size*size*12):
            cp = capture(size,depth)
        assert any("pack_0_" in call for call in cp.calls)
    else:
        cp = capture(size,depth)
    source = cp.source.replace('extern "C" __global__ void','void').replace("float","Value")
    assert source.count("__syncthreads();") == 1
    source = source.replace("__shared__", "static").replace("    const Value a0=", "    if (!phase) {\n    const Value a0=")
    source = source.replace("    __syncthreads();","    return;\n    }")
    u = size >> depth
    mul = 7**depth*u**3
    additions = 7**depth*(u-1)*u*u + 6*(7**depth-4**depth)*u*u
    return f"""
namespace trial{index} {{
int phase;
{source}
constexpr int n={size};
static Value a[n*n],b[n*n],c[n*n],scratch[{cp.count+1}];
bool check() {{
    for (int seed=1;seed<=2;++seed) {{
        for (int i=0;i<n*n;++i) {{
            a[i].x=(i*13*seed+i/5)%19-9;
            b[i].x=(i*7*seed+i/3)%11-5;
            c[i].x=-123456;
        }}
        for (auto &v:scratch) v.x=314159;
        adds=muls=0;
        {chr(10).join(cp.calls)}
        if (muls!={mul}LL || adds!={additions}LL || scratch[{cp.count}].x!=314159) return false;
        for (int i=0;i<n;++i) for (int j=0;j<n;++j) {{
            long long sum=0;
            for (int k=0;k<n;++k) sum+=a[i*n+k].x*b[k*n+j].x;
            if (c[i*n+j].x!=sum) return false;
        }}
    }}
    return true;
}}
}}
"""


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    for size, depth in ((2048,8),(8192,10),(10240,10),(12288,10),(14336,10),(16384,11),(20480,11)):
        layers, amount = sf.schedule(size,depth)
        assert 1 + sum(step or 1 for step,_,_ in layers) == depth
        leaf = size >> depth
        assert leaf in (8,10,12,14) and amount <= sf.CAP
        assert 2*7*leaf**2*4 < 48*1024
        assert layers[-1][1] == 2*leaf
        print(size,depth,leaf,amount)
    cases = [(16,1),(40,2),(96,3),(112,3),(160,4),(128,4,True)]
    source = HEADER + "\n".join(fixture(i,*case) for i,case in enumerate(cases))
    source += "int main(){" + "".join(f"if(!trial{i}::check())return {i+1};"
                                      for i in range(len(cases))) + "}\n"
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
        exe = str(Path(tmp)/"fixture")
        subprocess.run([os.getenv("CXX","c++"),"-std=c++17","-O0","-x","c++","-","-o",exe],
                       input=source.encode(),check=True,env=dict(os.environ,TMPDIR=tmp))
        subprocess.run([exe],check=True)
    print("All outputs, addition counts and multiplication counts match in six CPU fixtures.")


if __name__=="__main__":
    main()
