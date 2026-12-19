"""Batched 16x16 and 32x32 complex64 multiplication on the Apple M5.

Each 16-lane tile runs a 4x4 commutative scalar circuit. The two optional
interpolations apply only to scalar products of right entries. Outer block
products retain their order. A 32x32 product uses Strassen's seven 16x16
products with the input sums fused into the initial loads.
"""
from functools import lru_cache

import torch

from gpu_tiles import sum_expression
from orbit_match import orbit_relations
from reductions import projective


def _recoveries(scheme):
    """Use the least frequent output column in each matched orbit as pivot."""
    rules = {}
    seen = set()
    for relation in orbit_relations(scheme):
        if seen.intersection(relation) or len(relation) != 8:
            raise ValueError("expected disjoint eight-term orbits")
        seen.update(relation)
        # Recognition normalizes each projective line. Undo the square of
        # its scale because the shader consumes actual scheme coefficients.
        weights = {t: w / projective(scheme[t][1])[1]**2 for t, w in relation.items()}
        pivot = min(weights, key=lambda t: (sum(bool(x) for x in scheme[t][2]), t))
        rule = {t: -w / weights[pivot] for t, w in weights.items() if t != pivot}
        # Check the reconstruction in the actual shader basis, including
        # the scales introduced when making the tile sums sparse.
        right = scheme[pivot][1]
        for i in range(16):
            for j in range(16):
                value = sum(c*scheme[t][1][i]*scheme[t][1][j] for t, c in rule.items())
                if value != right[i]*right[j]:
                    raise ValueError("invalid correction in the shader basis")
        rules[pivot] = rule
    if len(rules) != 2:
        raise ValueError("expected two matched orbits")
    return rules


# Row-major quadrants with leading dimension 32. Both dispatch strategies
# use the same seven pairs of linear combinations.
_STRASSEN_CASES = """
        case 0: A[id]=x[0]+x[528]; B[id]=y[0]+y[528]; break;
        case 1: A[id]=x[512]+x[528]; B[id]=y[0]; break;
        case 2: A[id]=x[0]; B[id]=y[16]-y[528]; break;
        case 3: A[id]=x[528]; B[id]=y[512]-y[0]; break;
        case 4: A[id]=x[0]+x[16]; B[id]=y[528]; break;
        case 5: A[id]=x[512]-x[0]; B[id]=y[0]+y[16]; break;
        case 6: A[id]=x[16]-x[528]; B[id]=y[512]+y[528]; break;
""".rstrip()

STRASSEN_LOAD = """
    uint start=1024*(batch/7)+32*(pos/16)+pos%16;
    device const float2 *x=a+start, *y=b+start;
    switch (batch%7) {""" + _STRASSEN_CASES + """
    }
"""

STRASSEN_STORE = """
    kernel void assemble(device const float2 *products, device float2 *out,
                         uint id [[thread_position_in_grid]]) {
        device const float2 *p=products+1792*(id/256)+id%256;
        uint start=1024*(id/256)+32*((id%256)/16)+id%16;
        out[start]=p[0]+p[768]-p[1024]+p[1536];
        out[start+16]=p[512]+p[1024];
        out[start+512]=p[256]+p[768];
        out[start+528]=p[0]-p[256]+p[512]+p[1280];
    }
"""


_FUSED_LOAD = """
    uint start=1024*batch+32*(pos/16)+pos%16;
    device const float2 *x=a+start, *y=b+start;
    float2 c00=0, c01=0, c10=0, c11=0;
    for (uint leaf=0; leaf<7; ++leaf) {
        // Finish every lane's gather before reusing the threadgroup arrays.
        if (leaf) threadgroup_barrier(mem_flags::mem_threadgroup);
        switch (leaf) {""" + _STRASSEN_CASES + """
        }
"""

_FUSED_STORE = """
        switch (leaf) {
            case 0: c00=result; c11=result; break;
            case 1: c10=result; c11-=result; break;
            case 2: c01=result; c11+=result; break;
            case 3: c00+=result; c10+=result; break;
            case 4: c00-=result; c01+=result; break;
            case 5: c11+=result; break;
            case 6: c00+=result; break;
        }
    }
    out[start]=c00;
    out[start+16]=c01;
    out[start+512]=c10;
    out[start+528]=c11;
"""


def source(n, scheme, shared):
    """Return a single-dispatch Metal kernel for one 256-thread group per pair."""
    if n == 16:
        return _source(scheme, shared, False)
    if n == 32:
        return _orbit_source(scheme, shared, _FUSED_LOAD, _FUSED_STORE)
    raise ValueError("expected n=16 or 32")


def _source(scheme, shared, strassen):
    load = STRASSEN_LOAD if strassen else "A[id]=a[256*batch+pos]; B[id]=b[256*batch+pos];"
    return _orbit_source(scheme, shared, load, "out[256*batch+pos]=result;",
                         STRASSEN_STORE if strassen else "")


def _orbit_source(scheme, shared, load, store, extra=""):
    if len(scheme) != 48:
        raise ValueError("expected the 48-term 4x4 outer scheme")
    rules = _recoveries(scheme) if shared else {}
    slots = {t: k for k, t in enumerate(t for rule in rules.values() for t in rule)}
    omitted = " || ".join(f"t=={p}" for p in rules) or "false"
    prepare = []
    for t, (u, v, _) in enumerate(scheme):
        x = sum_expression((w, f"A[{16*h}+s]") for h, w in enumerate(u))
        y = sum_expression((w, f"B[{16*h}+s]") for h, w in enumerate(v))
        prepare.append(f"case {t}: x={x}; y={y}; break;")
    scratch = table = save = ""
    if shared:
        indices = ",".join(str(slots.get(t, -1)) for t in range(48))
        scratch = "threadgroup float2 Q[56];"
        table = f"constant short slot[48]={{{indices}}};"
        save = "if (i==0 && slot[t]>=0) Q[4*slot[t]+j]=q;"
    gather = []
    for o in range(16):
        # In tr(ABC), the (r,c) product is paired with C[c,r].
        index = 4*(o % 4) + o//4
        terms = [(w[index], f"L[{16*t}+s]") for t, (_, _, w) in enumerate(scheme)]
        for p, rule in rules.items():
            correction = sum_expression((w, f"Q[{4*slots[t]}+j]") for t, w in rule.items())
            terms.append((-scheme[p][2][index], f"({correction})"))
        gather.append(f"case {o}: result={sum_expression(terms)}; break;")
    return f"""
    using namespace metal;
    {table}
    inline float2 cmul(float2 a, float2 b) {{
        return float2(a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x);
    }}
    inline float2 take(float2 v, uint src) {{
        return simd_shuffle(v, ushort(src));
    }}
    kernel void orbit(device const float2 *a, device const float2 *b, device float2 *out,
                      uint batch [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {{
        threadgroup float2 A[256], B[256], L[768];
        {scratch}
        uint id=32*sg+lane, s=id&15, o=id>>4, base=lane&16;
        uint i=s>>2, j=s&3, row=base+4*i;
        uint pos=64*(o>>2)+4*(o&3)+16*i+j;
        {load}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint next=(j+1)&3, prev=(j+3)&3, opp=j^2;
        for (uint t=o; t<48; t+=16) {{
            float2 x=0, y=0;
            switch(t) {{ {" ".join(prepare)} }}
            float2 xn=take(x,row+next), xp=take(x,row+prev), xo=take(x,row+opp);
            float2 yn=take(y,base+4*j+next);
            float2 r=cmul(x, take(y,base+5*j)-(xn+xp+xo)
                          -(yn+take(y,base+4*j+prev)+take(y,base+4*j+opp)));
            // Four cyclic mixed edges per row. Each contributes to both endpoints.
            float2 edge=cmul(x+take(y,base+4*next+j), xn+yn);
            float2 d=r+edge+take(edge,row+prev);
            // Columns 0,1 produce the remaining two mixed edges of each row.
            // Columns 2,3 provide six slots for the pure products of the leaf.
            // Shuffles are uniform even when the multiplication is omitted.
            uint u=j<2 ? j : i;
            uint v=j==2 ? ((i+1)&3) : (u^2);
            float2 l=take(y,base+4*v+u), h=take(y,base+4*u+v);
            float2 z=0;
            if (j<2) z=cmul(x+l,xo+h);
            else if ((j==2 || i<2) && !({omitted})) z=cmul(l,h);
            d+=take(z,row+(j&1));
            float2 q=take(z,base+4*j+2)+take(z,base+4*prev+2)
                    +take(z,base+4*(j&1)+3);
            L[16*t+s]=d-q;
            {save}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The sum of incident pure products depends on j alone. Reconstruct
        // only its four entries, folded directly into affected output sums.
        float2 result=0;
        switch(o) {{ {" ".join(gather)} }}
        {store}
    }}
    {extra}
    """


@lru_cache(maxsize=4)
def _compile(source):
    return torch.mps.compile_shader(source)


def make_call(a, b, out, scheme, shared):
    """Return a zero-argument closure writing out = a @ b on resident batches."""
    if a.ndim != 3 or a.shape[1] != a.shape[2] or a.shape[1] not in (16, 32) or a.shape[0] < 1:
        raise ValueError("expected a nonempty (batch,n,n) input for n=16 or 32")
    for x in (a, b, out):
        if (x.shape != a.shape or x.dtype != torch.complex64 or x.device.type != "mps"
                or not x.is_contiguous() or x.is_conj() or x.is_neg()):
            raise ValueError("expected matching contiguous complex64 MPS tensors without view flags")
    strassen = a.shape[1] == 32
    lib = _compile(_source(scheme, shared, strassen))
    if strassen:
        tiles = torch.empty((a.shape[0], 7, 16, 16), dtype=a.dtype, device=a.device)

        def blocked():
            lib.orbit(a, b, tiles, threads=tiles.numel(), group_size=256)
            lib.assemble(tiles, out, threads=a.shape[0]*256)
        return blocked
    threads = a.numel()

    def call():
        lib.orbit(a, b, out, threads=threads, group_size=256)
    return call
