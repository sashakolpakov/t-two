"""CPU tests of signed.py. Run python3 -B -S test_signed.py with a C++ compiler.

Capture the actual build() launches, then compile the generated kernels for
serial execution with simulated CUDA indices. An instrumented scalar type
counts the binary operations and compares integer fixtures exactly. No GPU
or Python packages required. These tests do not cover CUDA compilation,
device performance or the floating-point error of deep recursions.
"""
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import os
import subprocess

import signed

NP = SimpleNamespace(int32=int, float32=float)


class Array:
    dtype = float
    flags = SimpleNamespace(c_contiguous=True)

    def __init__(self, name, shape):
        self.name, self.shape = name, shape
        self.size = shape[0]

    def __len__(self):
        return self.size

    def __getitem__(self, section):
        assert 0 <= section.start <= section.stop <= self.size
        return Array(f"{self.name}+{section.start}", (section.stop-section.start,))


class Capture:
    def __init__(self):
        self.calls = []

    def asarray(self, rows, dtype):
        self.table = rows
        return SimpleNamespace(name="path", nbytes=16*len(rows))

    def empty(self, count, dtype):
        self.count = count
        return Array("scratch", (count,))

    def RawModule(self, code):
        self.source = code
        return self

    def get_function(self, name):
        def record(grid, block, args):
            params = ','.join(str(x) if type(x)==int else x.name for x in args)
            self.calls.append(f'for(blockIdx.x=0;blockIdx.x<{grid[0]};++blockIdx.x) '
                              f'for(threadIdx.x=0;threadIdx.x<{block[0]};++threadIdx.x) '
                              f'{name}({params});')
        return record


def cycle():
    rng = Random(20261222)
    r,h,c = (rng.sample(range(16),16) for _ in range(3))
    def edges(left,right):
        return sorted((left[i],right[(i+k)%16]) for i in range(16) for k in (0,1))
    slots = {}
    for a,(i,t) in enumerate(edges(r,h)):
        for b,(u,j) in enumerate(edges(h,c)):
            if t==u:
                slots.setdefault((i,j),[]).append((a,b))
    return [[(*pairs[k],o) for o,pairs in enumerate(slots.values()) if k<len(pairs)]
            for k in (0,1)]


HEADER = """
long long adds=0, muls=0;
struct Value {
    long long x;
    Value operator+() const {return *this;}
    Value operator-() const {return {-x};}
    Value operator+(Value v) const {++adds; return {x+v.x};}
    Value operator-(Value v) const {++adds; return {x-v.x};}
    Value operator*(Value v) const {++muls; return {x*v.x};}
    void operator+=(Value v) {++adds;x+=v.x;}
    void operator-=(Value v) {++adds;x-=v.x;}
};
struct Dim {unsigned x;} blockIdx,threadIdx,blockDim={256};
"""


def fixture(number, size, depth, sparse, streamed):
    counts = (32,32,48) if sparse else (1,1,1)
    groups = cycle() if sparse else [[(0,0,0)]]
    cp = Capture()
    arrays = [Array(label,(n,size,size)) for n,label in zip(counts,"abc")]
    # Exercise the real streaming code at test-size widths.
    stages = [0]*streamed+[1]*((depth-streamed)%2)+[2]*((depth-streamed)//2)
    plan = []
    side,gates = size,1
    for stage in stages:
        side //= 2**(stage or 1)
        gates *= 7**stage
        plan.append((stage,side,gates))
    length = sum(sum(counts)*g*u*u for _,u,g in plan)
    with patch.object(signed,'schedule',return_value=(plan,4*length+16*counts[2])):
        run, scratch = signed.build(cp,NP,*arrays,groups,depth)
    run()
    assert scratch==4*cp.count+16*counts[2]
    code = cp.source.replace('extern "C" __global__ void','void').replace('float','Value')
    paths = sum(map(len,groups))
    price = 7**depth * paths * side**3
    stages = (7**depth-4**depth)//3
    a,b,c = counts
    operations = ((2*side*paths-c)*7**depth + (5*a+5*b+8*c)*stages)*side**2
    data = ','.join(str(x) for row in cp.table for x in row)
    all_paths = ','.join('{%d,%d,%d}' % p for group in groups for p in group)
    return f"""
namespace test{number} {{
{code}
static Value a[{a*size**2}],b[{b*size**2}],c[{c*size**2}],scratch[{length+1}];
static long long expected[{c*size**2}];
int path[]={{{data}}};
int contributions[][3]={{{all_paths}}};
bool check() {{
    const int n={size};
    for(int seed=1;seed<=2;seed++) {{
        int ix=0;
        for(auto &v:a) {{ ++ix; v.x=((ix*seed*17+ix/9)%11)-5; }}
        for(auto &v:b) {{ ++ix; v.x=((ix*seed*13+ix/7)%19)-9; }}
        for(auto &v:expected) v=0;
        for(auto &v:c) v.x=-1357911;
        for(auto &v:scratch) v.x=987654;
        for(auto &p:contributions)
            for(int i=0;i<n;++i) for(int j=0;j<n;++j)
                for(int k=0;k<n;++k)
                    expected[p[2]*n*n+i*n+j]+=a[p[0]*n*n+i*n+k].x*b[p[1]*n*n+k*n+j].x;
        adds=muls=0;
        {chr(10).join(cp.calls)}
        if(muls!={price}LL || adds!={operations-price}LL || scratch[{length}].x!=987654) return false;
        for(int i=0;i<{c*size**2};++i) if(c[i].x!=expected[i]) return false;
    }}
    return true;
}}
}}
"""


def main():
    if not __debug__:
        raise SystemExit("enable assertions")
    for counts in ((1,1,1),(32,32,48)):
        for size,depth in ((512,6),(2048,8)):
            layers,n = signed.schedule(size,depth,counts)
            assert layers[-1][1]==8 and n < 6*2**30
            assert sum(i or 1 for i,_,_ in layers)==depth
            print(counts,size,depth,"workspace",n)
    layers,n = signed.schedule(10240,10,(1,1,1))
    assert [s for s,_,_ in layers]==[0,0,0,1,2,2,2] and layers[-1][1]==10
    assert n==1863598816
    cases = [(80,3,False,1), (8,0,False,0), (8,1,True,0), (32,2,True,0),
             (24,3,False,0), (64,3,True,1), (32,4,True,2),
             (128,4,False,0), (16,3,False,3)]
    src = HEADER + '\n'.join(fixture(i,*x) for i,x in enumerate(cases))
    src += 'int main(){' + ''.join(f'if(!test{i}::check()) return {i+1};'
                                  for i in range(len(cases))) + '}\n'
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
        exe = str(Path(tmp)/"check")
        subprocess.run([os.getenv('CXX','c++'),'-std=c++17','-O0','-x','c++','-','-o',exe],
                       input=src.encode(),check=True,env=dict(os.environ,TMPDIR=tmp))
        subprocess.run([exe],check=True)
    print("All CPU fixtures matched direct products and exact operation counts.")


if __name__=="__main__":
    main()
