"""Metal transforms for one block LITA product using three real GEMMs."""

import lita_factored


def source(n, k, nl, ns, rank, columns=None, *, pencil=False):
    """Return MSL for A[n*k,n*k] @ B[n*k,n*columns], row-major complex64.

    Let h=k*k, j=k*columns, d=max(h,j). Launch exact 1D grids in order.

        lift_tiles(A, B, L, la, lb)          nl*d
        adjust_tiles(la, lb, S, sa, sb)      ns*d
        gates3(sa, sb, U, V, X, Y)           rank*d
        MPS matrix multiply X @ Y -> Z       3*rank independent real GEMMs
        gather3(Z, Wt, sa)                   ns*j
        gather(sa, St, la)                   nl*j
        finish_tiles(la, Lt, out)            n*n*j

    la, sa have nl*d, ns*d complex64 slots, lb, sb have nl*j, ns*j.
    X is float32 [3,rank,k,k]. Y and Z are float32 [3,rank,k,columns].
    All buffers are contiguous. X, Y and Z can also hold the complex
    workspaces when their lifetimes do not overlap.
    """
    if columns is None:
        columns = k
    if n not in (16, 32) or k < 1 or columns < 1:
        raise ValueError("expected LITA size 16 or 32 and positive tile dimensions")
    h, j = k*k, k*columns
    if 3 * rank * max(h, j) >= 2**32:
        raise ValueError("packed real matrices exceed 32-bit Metal indexing")

    if pencil:
        pack = """
        x[id]=v.y;
        x[size+id]=v.x+0.5773502691896258f*v.y;
        x[2*size+id]=v.x-0.5773502691896258f*v.y;
        """
        recover = "float2(0.5f*(b+c)-(4.0f/3.0f)*a, (b-c)*0.8660254037844386f)"
    else:
        pack = """
        x[id]=v.x;
        x[size+id]=v.y;
        x[2*size+id]=v.x+v.y;
        """
        recover = "float2(a-b,c-a-b)"
    # The reference gather and dot2 handle the output tile's j entries
    # as independent lanes. Left tiles have their own stride h.
    return lita_factored.source(n, j) + f"""
    constant uint H={h}, K={k}, C={columns}, R={rank};

    inline uint tile_index(uint block, uint pos, uint cols) {{
        uint i=(block/N)*K+pos/cols, j=(block%N)*cols+pos%cols;
        return i*(N*cols)+j;
    }}

    inline float2 lift_entry(device const float2 *x, device const uint *m,
                             uint r, uint pos, uint cols) {{
        float2 v=0;
        for (uint p=m[r], end=m[r+1]; p<end; p+=2)
            v+=as_type<float>(m[p+1])*x[tile_index(m[p],pos,cols)];
        return v;
    }}

    kernel void lift_tiles(device const float2 *a, device const float2 *b,
                           device const uint *m, device float2 *la, device float2 *lb,
                           uint id [[thread_position_in_grid]]) {{
        if (id<{nl}*H) la[id]=lift_entry(a,m,id/H,id%H,K);
        if (id<{nl}*B) lb[id]=lift_entry(b,m,id/B,id%B,C);
    }}

    inline float2 left_entry(device const float2 *x, device const uint *m, uint id) {{
        uint r=id/H;
        float2 v=0;
        for (uint p=m[r], end=m[r+1]; p<end; p+=2)
            v+=as_type<float>(m[p+1])*x[m[p]*H+id%H];
        return v;
    }}

    kernel void adjust_tiles(device const float2 *la, device const float2 *lb,
                             device const uint *m, device float2 *sa, device float2 *sb,
                             uint id [[thread_position_in_grid]]) {{
        if (id<{ns}*H) sa[id]=left_entry(la,m,id);
        if (id<{ns}*B) sb[id]=dot2(lb,m,id/B,id%B);
    }}

    inline void pack3(device float *x, uint id, uint size, float2 v) {{
        {pack}
    }}

    kernel void gates3(device const float2 *sa, device const float2 *sb,
                       device const uint *u, device const uint *v,
                       device float *x, device float *y,
                       uint id [[thread_position_in_grid]]) {{
        if (id<R*H) pack3(x,id,R*H,left_entry(sa,u,id));
        if (id<R*B) pack3(y,id,R*B,dot2(sb,v,id/B,id%B));
    }}

    kernel void gather3(device const float *z, device const uint *wt,
                        device float2 *sa, uint id [[thread_position_in_grid]]) {{
        uint r=id/B;
        float2 v=0;
        for (uint p=wt[r], end=wt[r+1]; p<end; p+=2) {{
            uint i=wt[p]*B+id%B;
            float a=z[i], b=z[R*B+i], c=z[2*R*B+i];
            v+=as_type<float>(wt[p+1])*{recover};
        }}
        sa[id]=v;
    }}

    kernel void finish_tiles(device const float2 *la, device const uint *lt,
                             device float2 *out, uint id [[thread_position_in_grid]]) {{
        // The trace pairing transposes the outer block index only.
        uint r=id/B, pos=id%B;
        out[tile_index((r%N)*N+r/N,pos,C)]=dot2(la,lt,r,pos);
    }}
    """
