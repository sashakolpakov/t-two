// K is the scalar leaf dimension. Z, add, sub, mul and scale are supplied
// by compensated.metal. CSR coefficients are triples (index, high, low).
constant uint D=K*K, H=K*(K-1)/2, R=14180, T=1024*D;

struct Term {
    uint index, left, right, firstL, firstR, degL, degR;
};

inline float2 coeff(device const uint *table, uint p) {
    return as_type<float2>(uint2(table[p+1],table[p+2]));
}

inline Z dotrow(device const Z *x, device const uint *table, uint row,
                uint pos, uint stride) {
    Z sum=0;
    for (uint p=table[row], end=table[row+1]; p<end; p+=3)
        sum=add(sum,scale(x[table[p]*stride+pos],coeff(table,p)));
    return sum;
}

// Within each outer tile, store [inner block][leaf position].
inline uint local_pos(uint pos) {
    uint r=pos/D, s=pos%D;
    return (K*(r/32)+s/K)*(32*K)+K*(r%32)+s%K;
}
inline uint matrix_position(uint tile, uint pos) {
    uint inside=local_pos(pos);
    return (tile/32)*(32*T)+(tile%32)*(32*K)
            +(inside/(32*K))*(1024*K)+inside%(32*K);
}
inline uint tr(uint r) {return (r%32)*32+r/32;}

kernel void first_lift(device const float2 *a, device const float2 *b,
                       device const uint *L, device Z *x, device Z *y,
                       uint i [[thread_position_in_grid]]) {
    uint r=i/T, pos=i%T;
    Z u=0,v=0;
    for (uint p=L[r],end=L[r+1]; p<end; p+=3) {
        uint j=matrix_position(L[p],pos);
        float2 w=coeff(L,p);
        u=add(u,scale(Z(a[j],0.0f,0.0f),w));
        v=add(v,scale(Z(b[j],0.0f,0.0f),w));
    }
    x[i]=u; y[i]=v;
}

kernel void pair_map(device const Z *a, device const Z *b,
                     device const uint *M, device Z *x, device Z *y,
                     constant uint *params, uint i [[thread_position_in_grid]]) {
    uint stride=params[0];
    x[i]=dotrow(a,M,i/stride,i%stride,stride);
    y[i]=dotrow(b,M,i/stride,i%stride,stride);
}

kernel void gather_map(device const Z *a, device const uint *M, device Z *out,
                       constant uint *params, uint i [[thread_position_in_grid]]) {
    uint stride=params[0];
    out[i]=dotrow(a,M,i/stride,i%stride,stride);
}

// Materialize a complete group of outer products, so every edge of a
// connected component and both trace supports stay in the same chunk.
kernel void expand_terms(device const Z *x, device const Z *y,
                         device const uint *U, device const uint *V,
                         device const Term *order, device Z *a, device Z *b,
                         constant uint *params, uint i [[thread_position_in_grid]]) {
    uint batch=params[1], slot=i%(batch*D);
    uint outer=order[params[0]+slot/D].index;
    uint pos=(i/(batch*D))*D+i%D;
    a[i]=dotrow(x,U,outer,pos,T);
    b[i]=dotrow(y,V,outer,pos,T);
}

kernel void second_lift(device const Z *a, device const Z *b,
                        device const uint *L, device Z *x, device Z *y,
                        constant uint *params, uint i [[thread_position_in_grid]]) {
    uint batch=params[1], stride=batch*D;
    uint pos=(i%batch)*D+(i%stride)/batch;
    x[i]=dotrow(a,L,i/stride,pos,stride);
    y[i]=dotrow(b,L,i/stride,pos,stride);
}

inline bool flip(Term o, Term t) {
    return o.left*t.left < o.right*t.right;
}
inline bool special(Term o, Term t, bool left) {
    return (o.index>=14170 || t.index>=14170 ||
            (left ? o.degL*t.degL : o.degR*t.degR)>1);
}
inline uint source_id(Term o, Term t, bool left, uint batch) {
    return left ? t.firstL*batch+o.firstL : t.firstR*batch+o.firstR;
}

// The nontrivial endpoints are the only corrections stored across leaves.
// Both ratios are signed units in the checked tables, so their squares are 1.
kernel void shared_pairs(device const Z *a, device const Z *b,
                         device const uint *U, device const uint *V,
                         device const Term *order, device const Term *inner,
                         device Z *q, constant uint *params,
                         uint i [[thread_position_in_grid]]) {
    uint batch=params[1], lane=i%batch, r=i/batch;
    Term o=order[params[0]+lane], t=inner[r];
    bool left=flip(o,t);
    if (!special(o,t,left) || source_id(o,t,left,batch)!=i ||
        o.index==R-1 || r==R-1) return;
    device const Z *x=left ? a : b;
    device const uint *m=left ? U : V;
    uint j=0;
    for (uint s=0;s<K;s++) for (uint l=s+1;l<K;l++) {
        Z y=dotrow(x,m,r,(s*K+l)*batch+lane,D*batch);
        Z z=dotrow(x,m,r,(l*K+s)*batch+lane,D*batch);
        q[(r*H+j++)*batch+lane]=mul(y,z);
    }
}

inline Z interpolate(device const Z *q, uint start, uint stride, bool left) {
    // Offsets are relative to term 14170. The last four U rows are
    // scaled by signed 2/49, hence the first four square weights
    // acquire the inverse square (49/2)^2.
    uint k=start+uint(left)*stride;
    Z f=sub(q[k],q[k+4*stride]);
    Z g=sub(q[k+stride],q[k+3*stride]);
    Z h=sub(q[start+8*stride],q[start+6*stride]);
    Z j=q[start+7*stride];
    Z v=add(f*8.0f,scale(g,float2(8.533333333333333f,-4.450480143229167e-7f)));
    if (left) v=scale(v,float2(600.25f,0.0f));
    return add(add(h,j),v);
}

// First reconstruct the missing inner coordinate. The final outer
// interpolation uses that result at the intersection of both supports.
kernel void trace_inner(device Z *q, device const Term *order,
                        constant uint *params, uint i [[thread_position_in_grid]]) {
    uint batch=params[1], lane=i%batch, p=i/batch;
    Term o=order[params[0]+lane];
    bool left=o.left<o.right;
    if (o.index==R-1 || (left ? o.firstL : o.firstR)!=lane) return;
    q[((R-1)*H+p)*batch+lane]=interpolate(q,((R-10)*H+p)*batch+lane,H*batch,left);
}

kernel void trace_outer(device Z *q, device const Term *inner,
                        constant uint *params, uint i [[thread_position_in_grid]]) {
    uint batch=params[1], last=(i+1)*batch-1;
    Term t=inner[i/H];
    bool left=t.left<t.right;
    if ((left ? t.firstL : t.firstR)!=t.index) return;
    q[last]=interpolate(q,last-9,1,left);
}

// The same row and pair schedule is compiled twice. Only the source of
// the pure corrections changes. A flipped product is (B^T A^T)^T.
template<bool reuse>
inline void leaf(device const Z *a, device const Z *b,
                 device const uint *U, device const uint *V,
                 device const Term *order, device const Term *inner,
                 device const Z *q, device Z *out, device const float *balance,
                 constant uint *params, uint i) {
    uint batch=params[1], r=i/batch, lane=i%batch;
    Term o=order[params[0]+lane], t=inner[r];
    bool left=flip(o,t);
    device const Z *x=left ? b : a;
    device const Z *y=left ? a : b;
    device const uint *m=left ? V : U;
    device const uint *n=left ? U : V;
    float factor=balance[o.index]*balance[r];
    float sf=left ? 1.0f/factor : factor, sv=1.0f/sf;
    Z v[D], pure[H];
    #pragma clang loop unroll(full)
    for (uint p=0;p<D;p++) {
        uint pos=left ? (p%K)*K+p/K : p;
        v[p]=sv*dotrow(y,n,r,pos*batch+lane,D*batch);
    }
    if (reuse && special(o,t,left)) {
        uint src=source_id(o,t,left,batch);
        for (uint j=0;j<H;j++) pure[j]=(sv*sv)*q[((src/batch)*H+j)*batch+src%batch];
    } else {
        uint j=0;
        for (uint s=0;s<K;s++) for (uint l=s+1;l<K;l++)
            pure[j++]=mul(v[s*K+l],v[l*K+s]);
    }
    #pragma clang loop unroll(disable)
    for (uint row=0;row<K;row++) {
        Z f[K], z[K], margins[K];
        for (uint s=0;s<K;s++) {
            uint pos=left ? s*K+row : row*K+s;
            f[s]=sf*dotrow(x,m,r,pos*batch+lane,D*batch);
            z[s]=0; margins[s]=v[s*K+s];
        }
        uint j=0;
        for (uint s=0;s<K;s++) for (uint l=s+1;l<K;l++) {
            Z p=add(f[s],v[l*K+s]), w=add(f[l],v[s*K+l]);
            Z mixed=sub(mul(p,w),pure[j++]);
            z[s]=add(z[s],mixed);
            z[l]=add(z[l],mixed);
            margins[s]=sub(margins[s],w);
            margins[l]=sub(margins[l],p);
        }
        for (uint s=0;s<K;s++) {
            uint pos=left ? s*K+row : row*K+s;
            out[(r*D+pos)*batch+lane]=add(z[s],mul(f[s],margins[s]));
        }
    }
}

#define LEAF_KERNEL(name, reuse) \
kernel void name(device const Z *a, device const Z *b, \
                 device const uint *U, device const uint *V, \
                 device const Term *order, device const Term *inner, \
                 device const Z *q, device Z *out, device const float *balance, constant uint *params, \
                 uint i [[thread_position_in_grid]]) { \
    leaf<reuse>(a,b,U,V,order,inner,q,out,balance,params,i); \
}
LEAF_KERNEL(independent, false)
LEAF_KERNEL(shared, true)

kernel void inner_finish(device const Z *a, device const uint *Lt, device Z *z,
                         device const Term *order, constant uint *params,
                         uint i [[thread_position_in_grid]]) {
    uint batch=params[1], stride=D*batch, lane=i%batch;
    uint id=order[params[0]+lane].index;
    uint r=i/stride, pos=(i%stride)/batch;
    z[id*T+tr(r)*D+pos]=dotrow(a,Lt,r,i%stride,stride);
}

kernel void outer_finish(device const Z *a, device const uint *Lt, device float2 *out,
                         uint i [[thread_position_in_grid]]) {
    uint r=i/T, pos=i%T;
    Z x=dotrow(a,Lt,r,pos,T);
    out[matrix_position(tr(r),pos)]=x.xy+x.zw;
}
