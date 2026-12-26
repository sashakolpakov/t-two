"""Exercise the generated 16-cycle code with integer arithmetic and CPU barriers.

Run python3 -B -S test_sparse_control.py. Uses a C++ compiler, no GPU or packages.
"""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import audit_grid as ag
import sparse_control as sc
from test_signed import NP, HEADER, Array, Capture


class Trace(Capture):
    def asarray(self, rows, dtype):
        self.table = rows
        return SimpleNamespace(name="route", nbytes=4*sum(map(len, rows)))


def simulate(src):
    """Run each rectangle as two 64-thread phases and retain the two carries per lane."""
    src = src.replace('extern "C" __global__ void', 'void').replace('__restrict__','')
    src = src.replace('__shared__','static').replace('float','Value')
    src = src.replace('Value first[7]={},carry[7]={};',
                      'static Value f[64][7],g[64][7]; Value *first=f[i],*carry=g[i];')
    src = src.replace('#pragma unroll 1','').replace('for (int k=0;k<16;++k) {','{ int k=phase/2;')
    src = src.replace('const Value f0_0=', 'if (!(phase%2)) { const Value f0_0=')
    src = src.replace('__syncthreads();','return; }',1)
    return src.replace('__syncthreads();','if (k!=15) return;')


def fixture(number, depth, seed, force_prefix):
    n = 8 << depth
    groups = ag.schedule.geometry(16,seed)[3]
    cp = Trace()
    arrays = [Array(key,(count,n,n)) for key,count in zip("abc",sc.COUNTS)]
    cap = 4*sum(sc.COUNTS)*n*n if force_prefix else sc.CAP
    with patch.object(sc,"CAP",cap):
        execute, amount = sc.build(cp,NP,*arrays,groups,depth)
    execute()
    assert amount == cp.count*4 + sc.TABLE_BYTES
    if force_prefix:
        assert any("pack_0_" in call for call in cp.calls)
    calls = [call.replace('for(threadIdx','for(phase=0;phase<32;++phase) for(threadIdx')
             if "cycle_control(" in call else call for call in cp.calls]
    paths = ','.join('{%d,%d,%d}' % p for group in groups for p in group)
    route = ','.join(str(x) for row in cp.table for x in row)
    count = ag.wc.signed(ag.wc.layout(seed),n,depth)
    products = 64*7**depth*8**3
    return f"""
namespace trial{number} {{
int phase;
{simulate(cp.source)}
constexpr int n={n};
static Value a[32*n*n],b[32*n*n],c[48*n*n],scratch[{cp.count+1}];
static long long expect[48*n*n];
int route[]={{{route}}};
int paths[][3]={{{paths}}};
bool check() {{
    int index=0;
    for (auto &v:a) {{ ++index; v.x=(index*13+index/5)%19-9; }}
    for (auto &v:b) {{ ++index; v.x=(index*11+index/7)%17-8; }}
    for (auto &v:c) v.x=-1000009;
    for (auto &v:scratch) v.x=313131;
    for (auto &path:paths)
        for (int i=0;i<n;++i) for (int j=0;j<n;++j) for (int k=0;k<n;++k)
            expect[path[2]*n*n+i*n+j]+=a[path[0]*n*n+i*n+k].x*b[path[1]*n*n+k*n+j].x;
    adds=muls=0;
    {chr(10).join(calls)}
    if (muls!={products}LL || adds!={count-products}LL || scratch[{cp.count}].x!=313131) return false;
    for(int i=0;i<48*n*n;++i) if(c[i].x!=expect[i]) return false;
    return true;
}}
}}
"""


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    layers, amount = sc.schedule(2048,8)
    assert [s for s,_,_ in layers] == [0,0,1,2,2]
    assert layers[-1] == (2,16,16807)
    assert amount == 3349692864 < sc.CAP
    seeds = ag.schedule.SEEDS
    cases = [(1,seeds[0],False),(2,seeds[1],False),(3,seeds[0],False),(3,seeds[1],True)]
    source = HEADER + "\n#define __fadd_rn(a,b) ((a)+(b))\n"
    source += "\n".join(fixture(i,*case) for i,case in enumerate(cases))
    source += "int main(){" + "".join(f"if(!trial{i}::check())return {i+1};"
                                      for i in range(len(cases))) + "}\n"
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
        exe = str(Path(tmp)/"fixture")
        subprocess.run([os.getenv("CXX","c++"),"-std=c++17","-O0","-x","c++","-","-o",exe],
                       input=source.encode(),check=True,env=dict(os.environ,TMPDIR=tmp))
        subprocess.run([exe],check=True)
    print("Both 16-cycle permutations passed all output and operation-count checks.")
    print("Width 2048, depth 8, explicit scratch bytes", amount)


if __name__ == "__main__":
    main()
