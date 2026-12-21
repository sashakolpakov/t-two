"""Stream four standard Strassen levels and split once more in registers."""
import plane_trials as pt
import register_trials as rt


def method(n):
    """Return Metal, native runner stages, scratch bytes and scalar counts."""
    if n < 512 or n % 512:
        raise ValueError("expected a positive multiple of 512")
    m, k = n//2, n//16
    # The leaf covers k/32 horizontal groups. Use clusters of four where
    # possible (10240), two at 9216, and one for the 512 smoke fixture.
    groups = k//32
    cluster = 4 if groups % 4 == 0 else 2 if groups % 2 == 0 else 1
    code, stages, space, _ = pt.standard4(n)
    _, tag, outer = code.partition("kernel void outer0")
    inner, plan, scratch, counts = rt.method(m, f"ss221{cluster}2")
    assert tag and len(stages) == 7*(len(plan)+2)
    assert space == dict(scratch, am=8*m*m, w=4*m*m)

    # The scalar outer kernels put two m by m matrices consecutively in
    # am. The packed inner kernels address the same buffer in float2 units.
    assert inner.count("device const float2 *b,") == 7
    assert inner.count("b[j+") == 192
    inner = inner.replace("device const float2 *b,", "")
    inner = inner.replace("b[j+", f"a[{m*m//2}u+j+")
    code = inner + "\n" + tag + outer

    # Retain the five-buffer S4 routing, replacing the inner dispatches
    # by the exact pack, register leaf and scatter grids from RS.
    for i, stage in enumerate(stages):
        pos = i % (len(plan)+2)
        if 1 <= pos <= len(plan):
            sub = plan[pos-1]
            if sub["name"] == "leaf":
                gemm = stage.pop("gemm")
                assert gemm == [k, k, k, 49]
                assert stage["buffers"] == sub["buffers"]
            else:
                assert stage["name"] == sub["name"]
                assert stage["threads"] == 2*sub["threads"]
            stage.update(name=sub["name"], threads=sub["threads"])
        stage["source"] = "wide_control.metal"

    # The first multiply-accumulate adds to zero and is already included
    # in 2*products. Record those initial adds separately for comparison.
    stats = {key: 7*counts[key] for key in
             ("tiles", "products", "outer_maps", "inner_maps", "init_add")}
    stats["leaf"] = counts["leaf"]
    stats["outer_maps"] += 18*m*m
    stats["total"] = 2*stats["products"] + stats["outer_maps"] + stats["inner_maps"]
    assert stats["outer_maps"] == 6*(7**4-4**4)*k*k
    assert stats["total"] == 7*counts["total"] + 18*m*m
    return code, stages, space, stats
