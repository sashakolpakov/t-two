"""Row-strip storage for the four register controls in quad_metal.

Pack all of Y once per outer group. Repeat pack X, leaf and scatter Z
over disjoint 32-row-aligned bands, retaining each complete K contraction.
The raw A and out pointers advance in float2 units. Packed X and Z use
local strip coordinates and Y keeps its original pitch in both axes.

Run OPENBLAS_NUM_THREADS=1 python3 -B strip_control.py for CPU checks.
"""
from functools import cache
import re

import quad_metal


LABELS = ("rs2", "rsq", "rg2", "rgq")
_MAP = re.compile(r"kernel void (pack|scatter)_(\d+)\([^{}]*\{([^{}]*)\}")
_HEAD = "    uint g=id/32, lane=id%32;"
_ACC = "\nfloat2 p0_"


def _pitch(body, pointer, old, new, count):
    """Change just the product stride. Offsets in the source count floats."""
    blocks = []

    def change(match):
        q, r = divmod(int(match[2]), old)
        if r:
            raise ValueError("unaligned packed block")
        blocks.append(q)
        return f"{pointer}[({match[1]}+{q*new}u)/2]"

    text = re.sub(rf"\b{pointer}\[\((i|dst|zidx)\+(\d+)u\)/2\]", change, body)
    assert blocks == list(range(count))
    return text


def _maps(source, k, rows, count):
    grid = "uint idx [[thread_position_in_grid]]) {"
    full, strip = k*k, rows*k

    def split(match):
        op, group, body = match.groups()
        if op == "scatter":
            stores = _pitch(body, "z", full, strip, count)
            return (f"kernel void scatter_{group}(device const float2 *z,device float2 *out,\n"
                    f"        constant uint *base,{grid}\n    out+=base[0];"+stores+"}")
        # Both generators emit the A arithmetic and stores first and
        # the B arithmetic and stores second. Only indexing is shared.
        left = body.index("float2 a0=")
        right = body.index("float2 b0=")
        prefix, x, y = body[:left], body[left:right], body[right:]
        assert not re.search(r"\b[by]\[", x) and not re.search(r"\b[ax]\[", y)
        x = _pitch(x, "x", full, strip, count)
        return (f"kernel void pack_y_{group}(device const float2 *b,device float2 *y,\n"
                f"        {grid}"+prefix+y+"}\n"
                f"kernel void pack_x_{group}(device const float2 *a,device float2 *x,\n"
                f"        constant uint *base,{grid}\n    a+=base[0];"+prefix+x+"}")

    result, changed = _MAP.subn(split, source)
    assert changed == 14
    return result


def _leaf(source, k, rows):
    # The tile grid is rectangular. B reads still range over all k rows
    # while X reads and Z writes range over only the current strip.
    group = 1 if k == 160 else 4
    r, c, t = rows//32, k//32, k//8
    assert c % group == 0 and source.count(_HEAD) == 1
    begin = source.index(_HEAD)+len(_HEAD)
    end = source.index(_ACC, begin)
    index = f"""
    uint product=g/{r*c}u;
    g%={r*c}u;
    uint row=(g/{group})%{r}*4, col=(g%{group}+g/{group*r}*{group})*4;
    x+=product*{rows*k//4}u+lane+row*{t}u*16u;
    y+=product*{k*k//4}u+lane+col*16u;
    z+=product*{rows*k//2}u+lane+(row*{t}u+col)*32u;"""
    return source[:begin]+index+source[end:]


def method(n, label):
    """Return Metal source, native stages, scratch bytes and the original prices."""
    if n not in (1280, 10240) or label not in LABELS:
        raise ValueError("expected 1280 or 10240 and an rs2, rsq, rg2 or rgq control")
    k, rows = n//8, 32 if n == 1280 else 320
    count = 49 if label.startswith("rs") else 48
    source, original, scratch, stats = quad_metal.method(n, label)
    assert len(original) == 21 and scratch == dict.fromkeys("xyz", 4*count*k*k)
    source = _maps(_leaf(source, k, rows), k, rows, count)
    stages = []
    for group in range(7):
        pack, leaf, scatter = original[3*group:3*group+3]
        assert [s["name"] for s in (pack, leaf, scatter)] == [
            f"pack_{group}", "leaf", f"scatter_{group}"]
        stages.append(dict(pack, name=f"pack_y_{group}", buffers=["b", "y"]))
        for first in range(0, k, rows):
            offset = first*n//2
            stages.extend([
                dict(pack, name=f"pack_x_{group}", buffers=["a", "x"],
                     threads=rows*k//2, params=[offset]),
                dict(leaf, threads=count*(rows//32)*(k//32)*32),
                dict(scatter, threads=rows*k//2, params=[offset]),
            ])
    space = dict(x=4*count*rows*k, y=4*count*k*k, z=4*count*rows*k)
    return source, stages, space, stats


@cache
def _check_layout(k, rows, quad):
    """Cover one complete 32-row band of each scalar-pair permutation."""
    n, t, c = 8*k, k//8, k//32
    if quad:
        quad_metal.check_indices(k, 2, False)

    def position(i, square, scatter):
        if square:
            raw = 2*i
            block, lane = raw//512, raw//16 % 32
            r = block//(2*c)*4+block//c % 2+raw//8 % 2*2
            q = block % c*4+raw//2 % 4
            tile = r*t+q
            packed = tile//2*64+lane*2+tile % 2
        else:
            tile, lane = i//64*2+i % 2, i//2 % 32
            packed = tile*32+lane if scatter else i
        loc = (lane & 17) | ((lane & 6) << 1) | ((lane & 8) >> 2)
        j = (tile//t*8+loc//4)*(n//2)+tile % t*4+loc % 4
        return packed, j

    # Every 32-row translation advances tile by 4*t and preserves lane,
    # both quad basis masks, and the peer SIMD indices. Test the far end.
    assert rows % 32 == k % rows == 0
    for square, scatter in ((quad, False), (False, True)):
        packed, natural = set(), set()
        for i in range(16*k):
            p, j = position(i, square, scatter)
            packed.add(p)
            natural.add(j)
            assert position(i+(k-32)*k//2, square, scatter) == (
                p+(k-32)*k//2, j+(k-32)*n//2)
        assert packed == set(range(16*k))
        assert natural == {r*n//2+q for r in range(32) for q in range(k//2)}

    cluster, r = (1 if k == 160 else 4), rows//32
    grid = {(g//cluster % r, g % cluster+g//(cluster*r)*cluster)
            for g in range(r*c)}
    assert grid == {(a, b) for a in range(r) for b in range(c)}
    # X,Y use float4 lane pairs across two tiles. Z uses one float2
    # per lane. The last row and column land exactly at each block end.
    assert ((rows//8-1)*t+t-2)*16+31 == rows*k//4-1
    assert ((t-1)*t+t-2)*16+31 == k*k//4-1
    assert ((rows//8-1)*t+t-1)*32+31 == rows*k//2-1


def verify(n, label):
    """Invert all map pitch changes and reconcile every strip dispatch."""
    if not __debug__:
        raise RuntimeError("enable assertions")
    old, plan, scratch, price = quad_metal.method(n, label)
    code, stages, space, stats = method(n, label)
    assert price == stats
    k, bands = n//8, 5 if n == 1280 else 4
    rows, count = k//bands, 49 if label.startswith("rs") else 48
    _check_layout(k, rows, label.endswith("q"))
    assert space == {key: size//(1 if key == "y" else bands) for key, size in scratch.items()}
    assert old.split(_HEAD)[0] == code.split(_HEAD)[0]
    assert old.split(_ACC, 1)[1].split("kernel void pack_")[0] == (
        code.split(_ACC, 1)[1].split("kernel void pack_")[0])
    controls = {f"{kind}_{j}": body for kind, j, body in _MAP.findall(old)}
    kernels = dict(re.findall(r"kernel void (\w+)\([^{}]*\{([^{}]*)\}", code))
    assert len(kernels) == 21
    it = iter(stages)
    for j in range(7):
        original = controls[f"pack_{j}"]
        prefix = original[:original.index("float2 a0=")]
        x = kernels[f"pack_x_{j}"].removeprefix("\n    a+=base[0];")
        y = kernels[f"pack_y_{j}"]
        z = kernels[f"scatter_{j}"].removeprefix("\n    out+=base[0];")
        assert x.startswith(prefix) and y.startswith(prefix)
        assert _pitch(x, "x", rows*k, k*k, count)+y[len(prefix):] == original
        assert _pitch(z, "z", rows*k, k*k, count) == controls[f"scatter_{j}"]
        full = next(it)
        assert full == dict(plan[3*j], name=f"pack_y_{j}", buffers=["b", "y"])
        assert full["threads"] == k*k//2
        for band in range(bands):
            a, leaf, out = next(it), next(it), next(it)
            assert a["name"] == f"pack_x_{j}" and a["buffers"] == ["a", "x"]
            assert out["name"] == f"scatter_{j}" and out["buffers"] == ["z", "out"]
            assert a["params"] == out["params"] == [band*rows*n//2]
            assert a["threads"] == out["threads"] == rows*k//2
            assert leaf["buffers"] == ["x", "y", "z"] and leaf["name"] == "leaf"
            assert leaf["threads"]*bands == plan[3*j+1]["threads"]
            assert leaf["threads"] == count*rows*k//32
    assert next(it, None) is None
    return len(stages), sum(space.values())


if __name__ == "__main__":
    for size in (1280, 10240):
        for name in LABELS:
            dispatches, scratch = verify(size, name)
            print(size, name, "dispatches", dispatches, "scratch bytes", scratch)
