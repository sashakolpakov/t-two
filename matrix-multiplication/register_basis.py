"""Horizontal sums shared between register Strassen blocks, layout 2."""
import re
from functools import cache
from types import FunctionType, SimpleNamespace

import register_leaf as rl


def left(a, ab, cd, d):
    h = a + d
    return h, cd, a, d, ab, cd - h, ab - h


def right(a, ab, cd, d):
    h = a + d
    return h, a, ab - h, cd - h, d, ab, cd


def kernel(n, batch, u=2, v=2, unroll=1, cluster=4):
    """Like register_leaf's s/2 kernel, consuming (a, a+b, c+d, d) on both sides."""
    # Keep the original layout, unrolling and epilogue without mutating the
    # generator's shared globals or doing string surgery on register names.
    base = rl.kernel
    forms = SimpleNamespace(left=left, right=right, combine=rl.bb.combine)
    generate = FunctionType(base.__code__, dict(base.__globals__, bb=forms))
    code, dispatch = generate(n, batch, "s", u, v, unroll, cluster, 2)
    assert code.count("float2 w") == 3 * (u + v) + 8 * u * v
    assert code.count("mac(p") == 7 * u * v
    return code, dispatch


_STORES = re.compile(r"\b([xy])\[([^\]]+)\]=([^;]+);")


def pack(code, k, control=False):
    """Transform only the input stores in a layout-2 register program.

    k is the side before the register step. Charge one scalar add for
    every stored float, including the half discarded by the select.
    """
    assert k > 0 and k % 16 == 0 and "rbOff" not in code
    if control:
        tag, dtype, index, mask = "pack_", "float2", "idx", 1
        address = r"\(i\+(\d+)u\)/2"
    else:
        tag, dtype, index, mask = "map[01]_", "float", "i", 2
        address = r"i\+(\d+)u"
    pattern = rf"(kernel void {tag}\d+\([^{{}}]*\{{)([^{{}}]*)\}}"
    # A pair of 8x8 tiles occupies 128 scalar positions. A tile row
    # contains 8*k floats. The two neighboring tiles share the SIMD
    # matrix lane and differ in bit 1 (scalar) or bit 0 (vector).
    parity = (f"\n    bool rbOff=((({index}/{4*k*mask}u)^"
              f"({index}/{mask}u))&1u)!=0u;")

    def rewrite(match):
        header, body = match.groups()
        assert f"uint {index} [[thread_position_in_grid]]" in header
        if control:
            assert "uint i=idx*2," in body
        outputs = {name: [] for name in re.findall(rf"device {dtype} \*([xy])\b", header)}
        assert len(outputs) == 1 + control

        def store(m):
            name, addr, rhs = m.groups()
            offset = re.fullmatch(address, addr)
            assert offset and name in outputs
            slot, rem = divmod(int(offset[1]), k*k)
            assert rem == 0
            outputs[name].append(slot)
            tmp = f"rb{name}{slot}"
            # Every SIMD lane executes the shuffle before the select.
            return (f"{dtype} {tmp}={rhs};\n"
                    f"    {dtype} {tmp}s={tmp}+simd_shuffle_xor({tmp},ushort({mask}));\n"
                    f"    {name}[{addr}]=rbOff ? {tmp}s : {tmp};")

        body = _STORES.sub(store, body)
        for slots in outputs.values():
            assert slots and sorted(slots) == list(range(len(slots)))
        return header + parity + body + "}"

    result, count = re.subn(pattern, rewrite, code)
    assert count and count == len(re.findall(rf"kernel void {tag}\d+\(", code))
    return result


def _check_forms():
    # Each (i,j) tests the coefficient of one ordered A_i B_j monomial.
    pairs = []
    for i in range(4):
        raw = tuple(int(q == i) for q in range(4))
        a, b, c, d = raw
        pre = a, a+b, c+d, d
        assert left(*pre) == rl.bb.left(*raw)
        assert right(*pre) == rl.bb.right(*raw)
        pairs.append((left(*pre), right(*pre)))
    for i, (x, _) in enumerate(pairs):
        for j, (_, y) in enumerate(pairs):
            out = rl.bb.combine(*(a*b for a, b in zip(x, y, strict=True)))
            assert out == tuple(int(i%2 == j//2 and q == 2*(i//2) + j%2)
                                for q in range(4))


@cache
def _check_span(k, width, stride, mask):
    # All subsequent 16-row spans translate by 16*k scalar slots, a
    # multiple of a SIMD group and of two tile rows in either layout.
    assert stride * width == 8*k and mask * width == 2
    seen = set()
    for s in range(16*k):
        idx, component = divmod(s, width)
        assert idx // 32 == (idx ^ mask) // 32
        peer = (idx ^ mask)*width + component
        # Invert the register's float4 read at a given matrix lane.
        pair, loc4 = divmod(s, 128)
        lane, part = divmod(loc4, 4)
        row, col = divmod(2*pair + part//2, k//8)
        assert peer == 128*pair + 4*lane + (part ^ 2)
        assert ((idx//stride ^ idx//mask) & 1) == ((row ^ col) & 1)
        pos = (lane & 17) | ((lane & 6) << 1) | ((lane & 8) >> 2)
        seen.add((8*row + pos//4)*k + 8*col + 2*(pos%4) + part%2)
    assert seen == set(range(16*k))


def _check_program(program, control):
    code, plan, _, stats = program
    h, rank = stats["leaf"], stats["tiles"]//7
    k, width = 2*h, 1 + control
    packed = pack(code, k, control)
    # Undo only the specified rewrite. This checks addresses and signed
    # wire expressions, plus byte equality of all unrelated kernels.
    dtype = "float2" if control else "float"
    idx = "idx" if control else "i"
    parity = (rf"\n    bool rbOff=\(\(\({idx}/(\d+)u\)\^"
              rf"\({idx}/(\d+)u\)\)&1u\)!=0u;")
    tests = re.findall(parity, packed)
    assert tests and len(set(tests)) == 1
    stride, mask = map(int, tests[0])
    _check_span(k, width, stride, mask)
    undo = (rf"{dtype} (rb[xy]\d+)=([^;]+);\n    "
            rf"{dtype} \1s=\1\+simd_shuffle_xor\(\1,ushort\({mask}\)\);\n    "
            r"([xy]\[[^\]]+\])=rbOff \? \1s : \1;")
    restored, stores = re.subn(undo, r"\3=\2;", re.sub(parity, "", packed))
    assert restored == code and stores == 2*rank
    maps = [s for s in plan if s["name"].startswith("pack_" if control else "map")]
    assert len(maps) == len(tests) and all(m["threads"]*width == k*k for m in maps)
    # Count SIMD lanes times the two scalar components of each vector add.
    old, stage = rl.kernel(k, rank, "s", 2, 2, 1, 4, 2)
    new, actual = kernel(k, rank)
    assert actual == stage
    threads = sum(s["threads"] for s in plan if s["name"] == "leaf")
    assert threads == stage["threads"]

    def cost(source):
        loop, post = source.split("for (uint k=")[1].split("}", 1)
        return threads*2*(loop.count("float2 w")*(k//16) + post.count("float2 w"))

    assert cost(old) == stats["inner_maps"]
    assert cost(new) == rank*h*h*(6*(k//32) + 8)
    assert stores*k*k == 8*rank*h*h
    assert cost(old) - cost(new) - stores*k*k == rank*h*h*(4*(k//32) - 8)


def check():
    """CPU checks on generated sources only. No Metal compiler or driver."""
    import compact_wide as cw
    import fragment_cut as fc

    if not __debug__:
        raise RuntimeError("enable assertions")
    _check_forms()
    cases = 0
    for d in (9, 10):
        for k in (64, 512):
            _check_program(cw.build(d, k, True), False)
            cases += 1
    for label in (*fc.VARIANTS, fc.RS, fc.RG):
        for n in (1024, 8192):
            _check_program(fc.method(label, n), label in (fc.RS, fc.RG))
            cases += 1
    return cases


if __name__ == "__main__":
    print("Verified 64 coefficients and", check(), "packed programs")
