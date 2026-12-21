"""Three outer product pairs with three faces per pair and a standard remainder."""
import blocked_bench as bb

PAIRS = ((1,2),(4,3),(5,6))  # zero-based, P1 handled separately
LEFT, RIGHT, OUT = bb.forms()


def form(name, signed, n, base):
    terms = []
    for k,w in enumerate(signed):
        if w:
            offset = n//2*(k//2*n+k%2)
            terms.append(("+" if w>0 else "-")+f"{name}[{base}+{offset}u]")
    return "".join(terms).lstrip("+")


def outer(n,g):
    m = n//2
    pack = f"""kernel void outer{g}(device const float *a,device const float *b,
        device float *l, device float *r,uint id [[thread_position_in_grid]]) {{
    uint j=(id/{m}u)*{n}u+id%{m}u;
    l[id]={form("a",LEFT[g],n,"j")};
    r[id]={form("b",RIGHT[g],n,"j")};
}}
kernel void return{g}(device const float *p,device float *out,
        uint id [[thread_position_in_grid]]) {{
    uint j=(id/{m}u)*{n}u+id%{m}u;
"""
    for i,w in enumerate(OUT[g]):
        if w:
            offset = m*(i//2*n+i%2)
            op = ("+=" if w>0 else "-=") if any(row[i] for row in OUT[:g]) else "="
            pack += f"    out[j+{offset}u]{op}p[id];\n"
    return pack+"}\n"


def paired(n, index):
    # A- and B+ supply the two full tables shared across all z slices.
    g,h = PAIRS[index]
    prefix = f"pair{index}"
    head = f"""kernel void {prefix}_prepare(device const float *a, device const float *b,
        device float *am, device float *bp,uint id [[thread_position_in_grid]]) {{
    uint f=id%K2, tile=id/K2;
    uint j=(tile/T*K+f/K)*N+tile%T*K+f%K;
    am[id]={form("a",LEFT[h],n,"j")};
    bp[id]={form("b",RIGHT[g],n,"j")};
}}
kernel void {prefix}_pack(device const float *a,device const float *b,
        device const float *am,device const float *bp,device const float *s,
        device float *l,device float *r,constant uint *p,
        uint f [[thread_position_in_grid]]) {{
    uint z=p[0], j=(f/K)*N+f%K;
    float ap[T],bm[T],sa,sb;
    #pragma unroll
    for (uint i=0;i<T;++i) {{
        uint j1=j+K*(z*N+i), j2=j+K*(i*N+z);
        ap[i]={form("a",LEFT[g],n,"j1")};
        bm[i]={form("b",RIGHT[h],n,"j2")};
        sa=i ? sa+ap[i] : ap[i];
        sb=i ? sb+bm[i] : bm[i];
    }}
    #pragma unroll
    for (uint x=0;x<T;++x) {{
        #pragma unroll
        for (uint y=0;y<T;++y) {{
            uint pos=(x*T+y)*K2+f;
            l[pos]=ap[x]+am[pos];
            r[pos]=bm[y]+bp[pos];
        }}
        uint i=(T*T+x)*K2+f;
        l[i]=sa+s[x*K2+f];
        r[i]=bm[x];
        l[i+T*K2]=ap[x];
        r[i+T*K2]=sb+s[(T+x)*K2+f];
    }}
}}
kernel void {prefix}_scatter(device const float *c,device const float *s,
        device float *out, constant uint *p, uint f [[thread_position_in_grid]]) {{
    uint z=p[0], j=(f/K)*N+f%K;
    float col[T], row[T];
    #pragma unroll
    for (uint x=0;x<T;++x) {{
        #pragma unroll
        for (uint y=0;y<T;++y) {{
            float v=c[(x*T+y)*K2+f];
            row[x]=y ? row[x]+v : v;
            col[y]=x ? col[y]+v : v;
        }}
    }}
    #pragma unroll
    for (uint i=0;i<T;++i) {{
        uint j1=j+K*(z*N+i), j2=j+K*(i*N+z);
        float u=col[i]-c[(T*T+i)*K2+f]-s[(2*T+i)*K2+f];
        float v=row[i]-c[(T*T+T+i)*K2+f]-s[(3*T+i)*K2+f];
"""
    # P2 initializes C10 and P3 initializes C01. Overlaps at i=z
    # within one slice are owned by one thread.
    for z,loc,val in ((g,"j1","u"),(h,"j2","v")):
        for i,w in enumerate(OUT[z]):
            if w:
                offset = n//2*(i//2*n+i%2)
                op = "=" if index==0 and i in (1,2) else ("+=" if w>0 else "-=")
                head += f"        out[{loc}+{offset}u]{op}{val};\n"
    return head+"    }\n}\n"


MARGINS = """
kernel void margins(device const float *am, device const float *bp,
        device const float *c, device float *s, uint f [[thread_position_in_grid]]) {
    float ac[T],br[T],cc[T],cr[T];
    #pragma unroll
    for (uint x=0;x<T;++x) {
        #pragma unroll
        for (uint y=0;y<T;++y) {
            uint pos=(x*T+y)*K2+f;
            float u=am[pos], v=bp[pos], w=c[pos];
            ac[y]=x ? ac[y]+u : u;
            br[x]=y ? br[x]+v : v;
            cc[y]=x ? cc[y]+w : w;
            cr[x]=y ? cr[x]+w : w;
        }
    }
    #pragma unroll
    for (uint i=0;i<T;++i) {
        s[i*K2+f]=ac[i];
        s[(T+i)*K2+f]=br[i];
        s[(2*T+i)*K2+f]=cc[i];
        s[(3*T+i)*K2+f]=cr[i];
    }
}
"""


def build(n, use_pairs, depth=3):
    assert depth in (2,3) and n%(2<<depth)==0
    t = 1<<depth
    m, k = n//2, n//(2*t)
    source,_ = bb.strassen(m,depth)
    path = ("pairs" if use_pairs else "deep")+str(depth)+".metal"
    source += f"\nconstant uint T={t}, K={k}, K2={k*k}, N={n};\n"
    steps = []

    def shader(name,threads,args,*params):
        stage = dict(name=name,source=path,threads=threads,buffers=args.split())
        if params:
            stage["params"] = list(params)
        steps.append(stage)

    def batch(count,args="x y z"):
        steps.append(dict(gemm=[k,k,k,count],buffers=args.split()))

    for g in range(1 if use_pairs else 7):
        source += outer(n,g)
        shader(f"outer{g}",m*m,"a b am bp")
        for j in range(7):
            shader(f"pack_{j}",k*k,"am bp x y")
            batch(7**(depth-1))
            shader(f"scatter_{j}",k*k,"z w")
        shader(f"return{g}",m*m,"w out")
    if use_pairs:
        source += MARGINS
        for index in range(len(PAIRS)):
            source += paired(n,index)
            prefix = f"pair{index}"
            shader(prefix+"_prepare",m*m,"a b am bp")
            batch(t*t,"am bp z")
            shader("margins",k*k,"am bp z w")
            for j in range(t):
                shader(prefix+"_pack",k*k,"a b am bp w x y",j)
                batch(t*t+2*t)
                shader(prefix+"_scatter",k*k,"z w out",j)
    count = t*t+2*t if use_pairs else 7**(depth-1)
    alloc = {key:4*k*k*count for key in "xyz"}
    alloc.update(am=4*m*m,bp=4*m*m,w=4*m*m)
    return source, steps, alloc
