"""Fuse signed path pairs in the order-20 cyclic register product.

method(n) returns source, native_runner stages, scratch bytes and prices.
Run OPENBLAS_NUM_THREADS=1 python3 -B path_metal.py for CPU checks only.
The two contractions of a pair share seven register accumulators per
16x16 output tile. Decoding once changes the floating-point sum order.
"""
import re

import compact_wide
import live_maps
import path_coalescing as paths
import register_leaf


def _routes(plan):
    """One uint per Z block. Each 16-bit half is an X,Y byte pair."""
    assert all(len(s.reps) < 255 for s in plan)
    assert all(sign == 1 for sign in plan.product_signs)
    addresses = [x | (y << 8) for x, y in zip(plan.x.index, plan.y.index, strict=True)]
    return [addresses[g[0]] | ((addresses[g[1]] if len(g) == 2 else 0xffff) << 16)
            for g in plan.z.members]


def _leaf(k, source):
    """Reuse C2's accumulator declarations, exact K loop and reconstruction."""
    original, _ = register_leaf.kernel(k, 1, "s", 2, 2, 2, 4, 2)
    assert source.startswith(original)
    body = original.split("kernel void leaf(")[1]
    row = re.search(r"    uint row=.*;", body)[0]
    start = body.index("float2 p0_0_0=")
    loop = body.index("#pragma unroll 2\n")
    end = body.index("\n}\n", loop)+2
    init, contract, decode = body[start:loop], body[loop:end], body[end:]
    assert contract.count("mac(p") == 28 and decode.count("z[") == 16
    # One thread index spans a scalar pair in Z and a float4 in X,Y.
    # Keep the lane and 32x32 grid permutation independent of the route.
    tiles, t, pitch = (k//32)**2, k//8, k*k//4
    return f"""kernel void path_leaf(device const float4 *X,device const float4 *Y,
        device float2 *z,constant uint *routes,uint id [[thread_position_in_grid]]) {{
    uint g=id/32, lane=id%32;
    uint dst=g/{tiles}u, entry=routes[dst];
    g%={tiles}u;
{row}
    X+=lane+row*{t}u*16u;
    Y+=lane+col*16u;
    z+=dst*{2*pitch}u+lane+(row*{t}u+col)*32u;
    device const float4 *x=X+(entry&255u)*{pitch}u;
    device const float4 *y=Y+((entry>>8)&255u)*{pitch}u;
{init}{contract}
    if ((entry>>16)!=65535u) {{
        x=X+((entry>>16)&255u)*{pitch}u;
        y=Y+(entry>>24)*{pitch}u;
{contract}
    }}{decode}"""


def _suffix(text, tape, slot, transpose):
    """Keep the C2 cut addresses and emit a smaller signed suffix."""
    graph = live_maps.Graph(text)
    reduced = slot.restrict(tape)
    # Before live_maps.reorder, every kernel is loads, gates, stores.
    # The original X,Y stores and Z loads enumerate contiguous blocks.
    src, dst = tape.n, len(tape.outputs)
    if transpose:
        src, dst = dst, src
    assert sorted(graph.loads) == list(range(src))
    assert graph.stores == list(range(len(graph.lines)-dst, len(graph.lines)))
    count = len(slot.reps) if transpose else src
    lines = graph.lines[:count]
    gates = []
    data = [compact_wide.wide.Float(f"u{i}", gates) for i in range(count)]
    values = reduced.transpose(data) if transpose else reduced.apply(data)
    assert len(values) == (dst if transpose else len(slot.reps))
    lines.extend(s+"\n" for s in gates)
    for idx, value in zip(graph.stores[:len(values)], values, strict=True):
        target = graph.lines[idx].split("=")[0]  # Includes any accumulation '+'.
        lines.append(f"{target}={value.text};\n")
    return graph.prefix+"".join(lines)+"}"


def _generate(n, check):
    if n not in (1280, 10240):
        raise ValueError("expected 1280 or 10240")
    k = n//20
    code, stages, space, stats = compact_wide.build(10, k, True)
    assert code.count("#pragma unroll 1\n") == 1
    code = code.replace("#pragma unroll 1\n", "#pragma unroll 2\n")
    groups, layers, *_ = compact_wide.wide.cut(10)
    assert tuple(map(tuple, groups)) == paths.batches(10)
    changes, counts = {}, []
    for j, ids in enumerate(groups):
        plan = paths.compact(10, j).unsigned_products()
        count = len(plan.z.reps)
        counts.append(count)
        assert len(plan.x.reps) == len(plan.y.reps) == count
        if count == len(ids):
            continue
        names = (f"map0_{j}", f"map1_{j}", f"adj{j}")
        for s, name in enumerate(names):
            changes[name] = layers[s].groups[j][1], plan[s], s == 2
        leaf = stages[4+4*j]
        assert leaf["name"] == "leaf" and leaf["buffers"] == ["x", "y", "out"]
        assert leaf["threads"] == len(ids)*32*(k//32)**2
        leaf.update(name="path_leaf", params=_routes(plan), threads=count*32*(k//32)**2)

    def replace(match):
        args = changes.pop(match[1], None)
        return _suffix(match[0], *args) if args else match[0]

    before = live_maps.KERNEL.sub(replace, code)+"\n"+_leaf(k, code)+"\n"
    assert not changes
    after = live_maps.reorder(before, ahead=8)
    # Keep rank, batches and tiles as counts of original contraction segments.
    # A paired tile consumes two segments of length k/2 and decodes once.
    outputs, h = sum(counts), k//2
    pairs = stats["rank"]-outputs
    assert pairs == 270
    stats.update(basis_adds=0, pairs_per_slot=pairs, unique_per_slot=outputs,
                 output_batches=counts, decoded_tiles=7*outputs, paired_tiles=7*pairs,
                 saved_bytes=16*pairs*k*k)
    stats["linear"] -= pairs*k*k
    stats["inner_maps"] -= 8*pairs*h*h
    stats["map_words"] -= 3*pairs*k*k
    stats["total"] = stats["linear"] + stats["inner_maps"] + 2*stats["products"]
    if check:
        live_maps.verify(before, after, stages, space, n)
        _check(k, code, after, stages, space, stats)
    return after, stages, space, stats


def method(n):
    return _generate(n, False)


def _check(k, original, code, stages, space, stats):
    grade = paths.verify(10, k)
    assert stats["linear"] == grade["map_ops"][1]
    assert stats["map_words"] == grade["map_blocks"][1]*k*k
    assert stats["products"] == grade["products"]
    assert stats["total"] == grade["total_concatenated"]
    assert stats["saved_bytes"] == grade["saved_bytes"]
    assert sum(space.values())+12*(20*k)**2 == 2602*k*k*4
    assert [s["buffers"] for s in stages[4:-1:4]] == [["x", "y", "out"]]*29
    baseline = {m[1]: m[0] for m in live_maps.KERNEL.finditer(original)}
    kernels = {m[1]: m[0] for m in live_maps.KERNEL.finditer(code)}
    assert baseline.keys() == kernels.keys()
    assert live_maps.KERNEL.sub("", code).startswith(live_maps.KERNEL.sub("", original))
    assert kernels["finish"] == live_maps.reorder(baseline["finish"])
    # Each original tile covers all 32 lanes, four 8x8 rows/columns,
    # and every K pair. The routed offsets translate whole blocks only.
    side, cluster = k//32, min(4, k//32)
    grid = {(g//cluster % side, g % cluster+g//(cluster*side)*cluster)
            for g in range(side*side)}
    assert grid == {(i, j) for i in range(side) for j in range(side)}
    t = k//8
    assert 31+((t-1)*t+t-2)*16 == k*k//4-1
    assert 31+((t-1)*t+t-1)*32 == k*k//2-1
    pairs = outputs = 0
    for j, ids in enumerate(paths.batches(10)):
        plan = paths.compact(10, j).unsigned_products()
        count = len(plan.z.reps)
        outputs += count
        left, right, leaf, adj = stages[2+4*j:6+4*j]
        names = [left["name"], right["name"], adj["name"]]
        assert names == [f"map0_{j}", f"map1_{j}", f"adj{j}"]
        assert leaf["threads"] == count*32*side*side
        if count == len(ids):
            assert leaf["name"] == "leaf" and "params" not in leaf
            for name in names:
                assert kernels[name] == live_maps.reorder(baseline[name])
            continue
        assert leaf["name"] == "path_leaf" and len(leaf["params"]) == count <= 1024
        for r, value in enumerate(leaf["params"]):
            # Decode the four bytes independently of the route builder.
            a, b, c, d = value.to_bytes(4, "little")
            found = [(a, b)]
            if (c, d) != (255, 255):
                found.append((c, d))
                pairs += 1
            assert found == [(plan.x.index[p], plan.y.index[p]) for p in plan.z.members[r]]
            assert all(x < count and y < count for x, y in found)
        for s, name in enumerate(names):
            old, new = live_maps.Graph(baseline[name]), live_maps.Graph(kernels[name])
            assert old.prefix == new.prefix
            reads = lambda g: sorted(g.lines[i] for i in g.loads)
            writes = lambda g: sorted(g.lines[i].split("=")[0] for i in g.stores)
            if s == 2:
                assert writes(old) == writes(new)
                assert reads(new) == sorted(f"    float u{i}=out[i+{i*k*k}u];\n"
                                            for i in range(count))
            else:
                assert reads(old) == reads(new)
                assert writes(new) == sorted(f"    {'xy'[s]}[i+{i*k*k}u]" for i in range(count))
    assert pairs == grade["pairs_per_slot"] and outputs == grade["unique_per_slot"]


def verify(n):
    """Check source, dispatch coverage, prices and the exact signed path proof."""
    if not __debug__:
        raise RuntimeError("enable assertions")
    return _generate(n, True)[3]


if __name__ == "__main__":
    for n in (1280, 10240):
        s = verify(n)
        print(n, "paired outputs", s["pairs_per_slot"], "total", s["total"],
              "saved explicit bytes", s["saved_bytes"])
