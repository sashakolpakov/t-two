"""One 256-thread Apple GPU threadgroup per complex64 matrix product."""


def source(n, nl, ns, rank):
    """Return Metal source and per-pair scratch bytes for load_scheme(n)[:4].

    Bind A, B, out, L, S, U, V, Wt, St, Lt, then (only for size 32)
    a scratch buffer of batch * rank complex64 elements. Dispatch batch * 256
    threads in groups of 256. All three matrices use [batch, n, n] layout.
    """
    if n not in (16, 32):
        raise ValueError("expected LITA size 16 or 32")
    width = max(nl, ns)
    if n == 16:
        extra = ""
        products = f"threadgroup float2 z[{rank}];"
        fence = "mem_flags::mem_threadgroup"
        scratch = 0
    else:
        extra = "device float2 *scratch,"
        products = f"device float2 *z=scratch+ulong(batch)*{rank};"
        fence = "mem_flags::mem_threadgroup | mem_flags::mem_device"
        scratch = 8 * rank
    return f"""
    using namespace metal;

    inline float2 dot_row(threadgroup const float2 *x, device const uint *m, uint r) {{
        float2 y=0;
        for (uint p=m[r], end=m[r+1]; p<end; p+=2)
            y+=as_type<float>(m[p+1])*x[m[p]];
        return y;
    }}

    kernel void lita_single(device const float2 *a, device const float2 *b,
                            device float2 *out, device const uint *L,
                            device const uint *S, device const uint *U,
                            device const uint *V, device const uint *Wt,
                            device const uint *St, device const uint *Lt,
                            {extra}
                            uint batch [[threadgroup_position_in_grid]],
                            uint t [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {{
        threadgroup float2 x[{width}], y[{width}];
        {products}
        ulong base=ulong(batch)*{n*n};

        // Most L rows are singletons. Cooperate on the long rows in
        // each SIMD group, including the five full n*n linear forms.
        for (uint start=t-lane; start<{nl}; start+=256) {{
            uint r=start+lane;
            uint first=L[min(r,{nl}u)], last=L[min(r+1,{nl}u)];
            uint mask=simd_sum(last-first>16 ? (1u<<lane) : 0u);
            if (r<{nl} && last-first<=16) {{
                float4 v=0;
                for (uint p=first; p<last; p+=2) {{
                    ulong i=base+L[p];
                    v+=as_type<float>(L[p+1])*float4(a[i],b[i]);
                }}
                x[r]=v.xy; y[r]=v.zw;
            }}
            while (mask) {{
                uint j=start+ctz(mask);
                float4 v=0;
                for (uint p=L[j]+2*lane, end=L[j+1]; p<end; p+=64) {{
                    ulong i=base+L[p];
                    v+=as_type<float>(L[p+1])*float4(a[i],b[i]);
                }}
                v=simd_sum(v);
                if (lane==0) {{ x[j]=v.xy; y[j]=v.zw; }}
                mask&=mask-1;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Read the lift into registers before reusing the same storage
        // for S. The two planes stay disjoint throughout both transforms.
        float4 adjusted[{(ns+255)//256}];
        for (uint r=t; r<{ns}; r+=256) {{
            float4 v=0;
            for (uint p=S[r], end=S[r+1]; p<end; p+=2)
                v+=as_type<float>(S[p+1])*float4(x[S[p]],y[S[p]]);
            adjusted[r/256]=v;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r=t; r<{ns}; r+=256) {{
            x[r]=adjusted[r/256].xy;
            y[r]=adjusted[r/256].zw;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r=t; r<{rank}; r+=256) {{
            float2 u=dot_row(x,U,r), v=dot_row(y,V,r);
            z[r]=float2(u.x*v.x-u.y*v.y, u.x*v.y+u.y*v.x);
        }}
        threadgroup_barrier({fence});

        // Wt[0] has hundreds to thousands of terms. Give it one SIMD
        // group. The remaining rows are much shorter and fairly uniform.
        if (t<32) {{
            float2 v=0;
            for (uint p=Wt[0]+2*lane; p<Wt[1]; p+=64)
                v+=as_type<float>(Wt[p+1])*z[Wt[p]];
            v=simd_sum(v);
            if (lane==0) x[0]=v;
        }}
        for (uint r=1+t; r<{ns}; r+=256) {{
            float2 v=0;
            for (uint p=Wt[r], end=Wt[r+1]; p<end; p+=2)
                v+=as_type<float>(Wt[p+1])*z[Wt[p]];
            x[r]=v;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r=t; r<{nl}; r+=256) y[r]=dot_row(x,St,r);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r=t; r<{n*n}; r+=256)
            out[base+(r%{n})*{n}+r/{n}]=dot_row(y,Lt,r);
    }}
    """, scratch
