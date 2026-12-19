"""Sparse factored LITA reference for batched complex64 products on MPS.

At setup, specialize the pinned rational generator. Write each of its three
trace factors as F S L, where L computes the signed lift and corrections,
S forms the adjusted entries, weighted row/column sums and g, and F contains
the short per-product formulas. Check the composition exactly over Q. The GPU
evaluates L and S for both inputs, fuses U,V with the products, then gathers
with W.T, S.T and L.T. Transpose the trace coordinates on the final store.
"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from urllib.request import urlopen

import numpy as np
import torch


URL = ("https://raw.githubusercontent.com/khoruzhii/lita/"
       "1486ce42b393f689f509ecd79717f8bc98a9d57b/scripts/lita.py")
DIGEST = "a0c08a59711df85cfb0e84289d5f940bad6c88dcfc27d399c227429279b75c35"


def _generator(path):
    if path is None:
        with urlopen(URL, timeout=30) as response:
            source = response.read()
    else:
        source = Path(path).read_bytes()
    if sha256(source).hexdigest() != DIGEST:
        raise ValueError("pinned LITA generator hash mismatch")
    module = ModuleType("pinned_lita")
    exec(compile(source, URL, "exec"), vars(module))
    return module


def _factor(gen, n):
    """Cut the generator at two sets of shared linear forms."""
    form = gen._Form
    original = gen._Lift(n)
    first, second = [], []

    def save(rows, f):
        rows.append(f)
        return form({len(rows) - 1: 1})

    # Reuse the generator's adjusted-entry formula with independent symbols
    # for its inputs. The lift shares signed boundary entries across blocks.
    lift = gen._Lift(n)
    lift._adjusted.clear()

    @lru_cache(maxsize=None)
    def signed(block, i, j):
        return save(first, original.signed_entry(block, i, j))

    lift.signed_entry = signed
    lift.rho = [save(first, f) for f in original.rho]
    lift.column0 = [save(first, f) for f in original.column0]
    lift.column1 = [save(first, f) for f in original.column1]
    lift.g = save(first, original.g)
    proxy = gen._Lift(n)
    proxy.g = save(second, lift.g)
    indices = range(lift.D + 1)
    for block in (0, 3):
        for i in indices:
            row = form.sum(lift.weight(k) * lift.entry(block, i, k) for k in indices)
            col = form.sum(lift.weight(k) * lift.entry(block, k, i) for k in indices)
            proxy.rows[block][i] = save(second, row)
            proxy.columns[block][i] = save(second, col)

    @lru_cache(maxsize=None)
    def adjusted(block, i, j):
        # Keep the pi == 0 test in _ordinary_edges exact in the formal basis.
        if (block, i, j) == (1, 0, 1):
            return proxy.g - adjusted(2, 1, 0)
        return save(second, lift.entry(block, i, j))

    proxy.entry = adjusted

    def expand(f, rows):
        return form.sum(rows[k] * v for k, v in f.numerators.items()) / f.denominator

    axes = ([], [], [])
    for construction in (gen._triangles, gen._ordinary_edges, gen._boundary_edges, gen._center):
        for short, full in zip(construction(proxy), construction(original), strict=True):
            for axis, f, expected in zip(axes, short, full):
                axis.append(f)
                if expand(expand(f, second), first) - expected:
                    raise ArithmeticError(f"LITA{n} factor mismatch at {construction.__name__}")
    if any(len(axis) != gen.lita_rank(n) for axis in axes):
        raise ArithmeticError("unexpected LITA rank")
    return first, second, *axes


def _csr(rows, transpose_dim=None):
    """Pack CSR pointers and interleaved (index, float32 weight) pairs."""
    data = [[(j, v/f.denominator) for j, v in f.numerators.items()] for f in rows]
    if transpose_dim is not None:
        cols = [[] for _ in range(transpose_dim)]
        for i, row in enumerate(data):
            for j, weight in row:
                cols[j].append((i, weight))
        data = cols
    # Pointers are absolute word offsets in a single 32-bit Metal buffer.
    ptr = np.cumsum([len(data) + 1] + [2*len(row) for row in data], dtype=np.int32)
    packed = np.empty(ptr[-1], dtype=np.int32)
    packed[:len(ptr)] = ptr
    entries = np.asarray([pair for row in data for pair in row])
    packed[len(ptr)::2] = entries[:, 0]
    packed[len(ptr)+1::2].view(np.float32)[:] = entries[:, 1]
    return torch.from_numpy(packed)


def load_scheme(n, path=None):
    """Build CPU sparse maps. Optionally supply the pinned scripts/lita.py locally."""
    if n not in (16, 32):
        raise ValueError("expected LITA size 16 or 32")
    l, s, u, v, w = _factor(_generator(path), n)
    return (n, len(l), len(s), len(u), _csr(l), _csr(s), _csr(u), _csr(v),
            _csr(w, len(s)), _csr(s, len(l)), _csr(l, n*n))


def source(n, batch):
    return f"""
    using namespace metal;
    constant uint B = {batch}, N = {n}, D = {n*n};

    // The inputs arrive matrix-major. Tile both transposes together so
    // consecutive threads can read consecutive samples in the lift.
    kernel void pack(device const float2 *a, device const float2 *b,
                     device float2 *x, device float2 *y,
                     uint group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]]) {{
        threadgroup float2 A[16][17], C[16][17];
        uint i=lane/16, j=lane%16;
        uint base=16*(group/(D/16)), element=16*(group%(D/16));
        uint at=(base+i)*D+element+j;
        if (base+i<B) {{ A[i][j]=a[at]; C[i][j]=b[at]; }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (base+j<B) {{
            x[(element+i)*B+base+j]=A[j][i];
            y[(element+i)*B+base+j]=C[j][i];
        }}
    }}
    inline float2 dot2(device const float2 *x, device const uint *m, uint r, uint b) {{
        float2 y = 0;
        for (uint p=m[r]; p<m[r+1]; p+=2)
            y += as_type<float>(m[p+1]) * x[m[p]*B+b];
        return y;
    }}
    kernel void lift(device const float2 *a, device const float2 *b,
                     device const uint *m, device float2 *x, device float2 *y,
                     uint id [[thread_position_in_grid]]) {{
        uint r=id/B, base=(id%B)*D;
        float2 u=0, v=0;
        for (uint p=m[r]; p<m[r+1]; p+=2) {{
            float w = as_type<float>(m[p+1]);
            u += w*a[base+m[p]];
            v += w*b[base+m[p]];
        }}
        x[id]=u; y[id]=v;
    }}
    kernel void adjust(device const float2 *x, device const float2 *y,
                       device const uint *m, device float2 *a, device float2 *b,
                       uint id [[thread_position_in_grid]]) {{
        a[id]=dot2(x,m,id/B,id%B);
        b[id]=dot2(y,m,id/B,id%B);
    }}
    kernel void gates(device const float2 *x, device const float2 *y,
                      device const uint *u, device const uint *v, device float2 *z,
                      uint id [[thread_position_in_grid]]) {{
        float2 a=dot2(x,u,id/B,id%B), b=dot2(y,v,id/B,id%B);
        z[id]=float2(a.x*b.x-a.y*b.y, a.y*b.x+a.x*b.y);
    }}
    kernel void gather(device const float2 *x, device const uint *m,
                       device float2 *y, uint id [[thread_position_in_grid]]) {{
        y[id]=dot2(x,m,id/B,id%B);
    }}
    kernel void finish(device const float2 *x, device const uint *m,
                       device float2 *out, uint id [[thread_position_in_grid]]) {{
        uint r=id/B, b=id%B;
        out[b*D+(r%N)*N+r/N]=dot2(x,m,r,b);
    }}
    """


@lru_cache(maxsize=8)
def _compile(n, batch):
    return torch.mps.compile_shader(source(n, batch))


def make_call(a, b, out, scheme, packed=False):
    """Return a zero-argument callable. All workspace is resident before the call."""
    n, nl, ns, rank, *tables = scheme
    if a.ndim != 3 or tuple(a.shape[1:]) != (n, n) or a.shape[0] < 1:
        raise ValueError(f"expected a nonempty (batch,{n},{n}) input")
    for x in (a, b, out):
        if (x.shape != a.shape or x.dtype != torch.complex64 or x.device.type != "mps"
                or not x.is_contiguous() or x.is_conj() or x.is_neg()):
            raise ValueError("expected matching contiguous complex64 MPS tensors without view flags")
    batch = a.shape[0]
    lib = _compile(n, batch)
    l, s, u, v, wt, st, lt = (t.to(a.device) for t in tables)
    la, lb, sa, sb, products = (a.new_empty((d, batch)) for d in (nl, nl, ns, ns, rank))

    def call():
        if packed:
            lib.pack(a, b, sa, sb, threads=((batch+15)//16)*16*n*n, group_size=256)
            lib.adjust(sa, sb, l, la, lb, threads=nl*batch)
        else:
            lib.lift(a, b, l, la, lb, threads=nl*batch)
        lib.adjust(la, lb, s, sa, sb, threads=ns*batch)
        lib.gates(sa, sb, u, v, products, threads=rank*batch)
        lib.gather(products, wt, sa, threads=ns*batch)
        lib.gather(sa, st, la, threads=nl*batch)
        lib.finish(la, lt, out, threads=n*n*batch)
    return call
