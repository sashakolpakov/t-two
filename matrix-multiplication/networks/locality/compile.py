"""Precompile candidate map variants without benchmarking them."""
from tiles import read, packed, shared_recovery, module
import cupy as cp
import sys
raw,plan,kernels,counts=read()
for name in sys.argv[1:]:
    if name=='sumtiles':
        src=shared_recovery(kernels,counts)
        shared=487*128
    else:
        src=packed(kernels,counts,int(name[-1]),name.startswith('cache'))
        shared=517*128 if name.startswith('cache') else 0
    module(cp,src,name,shared)
