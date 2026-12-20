// Compile with safe math and precise functions. Each complex component is
// a normalized pair of floats. The high parts are xy and the low parts zw.
typedef float4 Z;

inline Z ds_renorm(float2 hi, float2 lo) {
    float2 s = hi + lo;
    return Z(s, lo - (s - hi));
}

inline Z add(Z a, Z b) {
    // TwoSum recovers the rounding error even when the high parts cancel.
    float2 s = a.xy + b.xy;
    float2 t = s - a.xy;
    float2 e = (a.xy - (s - t)) + (b.xy - t);
    return ds_renorm(s, e + (a.zw + b.zw));
}

inline Z sub(Z a, Z b) {
    return add(a, -b);
}

// Two independent real products. Keep the rounded product separate from
// the explicit fused residual. The caller folds in the low parts once.
inline Z ds_products(Z a, Z b) {
    float2 p = a.xy * b.xy;
    float2 e = fma(a.xy, b.xy, -p);
    e = fma(a.zw, b.zw, e);
    e = fma(a.xy, b.zw, e);
    e = fma(a.zw, b.xy, e);
    return Z(p, e);
}

inline Z mul(Z a, Z b) {
    Z ib = Z(-b.y, b.x, -b.w, b.z);
    return add(ds_products(a.xxzz, b), ds_products(a.yyww, ib));
}

inline Z scale(Z a, float2 w) {
    Z p = ds_products(a, w.xxyy);
    return ds_renorm(p.xy, p.zw);
}
