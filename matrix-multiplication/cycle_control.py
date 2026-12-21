"""Full-depth FP32 standard Strassen control for native_runner.mm.

Prepend the same Metal header and SIMD dot8 as for the cycle. Products
are ordinary AB, with row-major input and output. Each outer digit is
streamed, the next digits expand in pairs, and one SIMD group evaluates
the last two splits without storing the 49 products in device memory.
"""

# Signed one-based indices. Quadrants are in row-major order.
LEFT = ((1, 4), (3, 4), (1,), (4,), (1, 2), (3, -1), (2, -4))
RIGHT = ((1, 4), (1,), (2, -4), (3, -1), (4,), (1, 2), (3, 4))
OUT = ((1, 4, -5, 7), (3, 5), (2, 4), (1, -2, 3, 6))


def form(row, names):
    assert row[0] > 0
    return names[row[0]-1] + "".join(("+" if j > 0 else "-") + names[abs(j)-1]
                                      for j in row[1:])


def leaf():
    # 32x32 = four quadrants, each containing four consecutive 8x8 tiles.
    lines = ["""kernel void std_leaf(device const float2 *a, device const float2 *b,
                     device float2 *z, uint id [[thread_position_in_grid]]) {
    uint lane = id%32u, base = (id/32u)*512u+lane;"""]
    for name in ("a", "b"):
        for i in range(16):
            lines.append(f"    float2 {name}{i}={name}[base+{32*i}u];")
    # Finish the fourth output early, retaining the usual summation order.
    for p in (0, 1, 2, 5, 3, 4, 6):
        for name, matrix in (("a", LEFT), ("b", RIGHT)):
            for j in range(4):
                src = [f"{name}{4*i+j}" for i in range(4)]
                lines.append(f"    float2 {name}_{p}_{j}={form(matrix[p], src)};")
        for j in range(7):
            x = form(LEFT[j], [f"a_{p}_{i}" for i in range(4)])
            y = form(RIGHT[j], [f"b_{p}_{i}" for i in range(4)])
            lines.append(f"    float2 m{p}_{j}=dot8({x},{y},lane);")
        for j, row in enumerate(OUT):
            val = form(row, [f"m{p}_{i}" for i in range(7)])
            lines.append(f"    float2 v{p}_{j}={val};")
        for i, row in enumerate(OUT):
            if abs(row[-1]) == p+1:
                for j in range(4):
                    val = form(row, [f"v{k}_{j}" for k in range(7)])
                    lines.append(f"    z[base+{32*(4*i+j)}u]={val};")
    return "\n".join(lines)+"\n}\n"


def offsets(n, levels, width):
    """Offsets of physical submatrices in nested quadrant order."""
    result = [0]
    for j in range(1, levels+1):
        step = (n >> j)//width
        result = [h+step*(r*n+c) for h in result for r in range(2) for c in range(2)]
    return result


def stage_map(name, n, levels, count, slot, src_half, dst_half):
    """Encode one or two splits, or their transpose-side reconstruction.

    count is the number of parent matrices. The right input can share a
    buffer with the left by occupying a disjoint second region. Every
    intermediate is row-major except the tiles feeding std_leaf.
    """
    reverse = slot == 2
    width = 2 if reverse else 4
    ty = f"float{width}"
    m = n >> levels
    side = m*m//width
    block = n*n//width
    rank = 7**levels
    read = src_half*count*block
    write = dst_half*count*rank*side
    matrix = (LEFT, RIGHT, OUT)[slot]
    lines = [f"""kernel void {name}(device const {ty} *src, device {ty} *dst,
                      uint id [[thread_position_in_grid]]) {{
    uint batch = id/{side}u, pos = id%{side}u;"""]
    if m == 32:
        # Two quadrant digits followed by a row and a vector within a tile.
        lines += [f"""    uint tile = pos/{64//width}u;
    uint row = 16u*(tile/8u)+8u*((tile/2u)%2u)+(pos/{8//width}u)%8u;
    uint col = {16//width}u*((tile/4u)%2u)+{8//width}u*(tile%2u)+pos%{8//width}u;"""]
    else:
        lines += [f"    uint row = pos/{m//width}u, col = pos%{m//width}u;"]
    lines += [f"    uint raw = {read}u+batch*{block}u+row*{n//width}u+col;",
              f"    uint tileBase = {write}u+batch*{rank*side}u+pos;"]
    a = [f"raw+{h}u" for h in offsets(n, levels, width)]
    b = [f"tileBase+{h*side}u" for h in range(rank)]
    if reverse:
        a, b = b, a
    for i, addr in enumerate(a):
        lines.append(f"    {ty} u{i}=src[{addr}];")
    if levels == 1:
        values = [form(row, [f"u{i}" for i in range(len(a))]) for row in matrix]
    elif reverse:
        # Fold each group of seven before the outer sum.
        for i in range(7):
            for j, row in enumerate(matrix):
                val = form(row, [f"u{7*i+k}" for k in range(7)])
                lines.append(f"    {ty} t{i}_{j}={val};")
        values = [form(row, [f"t{i}_{j}" for i in range(7)])
                  for row in matrix for j in range(4)]
    else:
        for i, row in enumerate(matrix):
            for j in range(4):
                val = form(row, [f"u{4*k+j}" for k in range(4)])
                lines.append(f"    {ty} t{i}_{j}={val};")
        values = [form(row, [f"t{i}_{j}" for j in range(4)])
                  for i in range(7) for row in matrix]
    for addr, expr in zip(b, values, strict=True):
        lines.append(f"    dst[{addr}]={expr};")
    return "\n".join(lines)+"\n}\n"


# Uniform modes for the streamed digits. The first contribution to each
# quadrant assigns the value so the destination never needs clearing.
STREAM = """
inline float4 std_select(device const float4 *x, constant uint *p) {
    float4 v=x[p[0]];
    if (p[2]==1u) v+=x[p[1]];
    if (p[2]==2u) v-=x[p[1]];
    return v;
}
kernel void std_split(device const float4 *a, device const float4 *b,
                      device float4 *x, device float4 *y, constant uint *p,
                      uint id [[thread_position_in_grid]]) {
    uint j=(id/p[0])*(2u*p[0])+id%p[0];
    x[id]=std_select(a+j,p+1);
    y[id]=std_select(b+j,p+4);
}
kernel void std_add(device const float4 *z, device float4 *out, constant uint *p,
                    uint id [[thread_position_in_grid]]) {
    uint j=(id/p[0])*(2u*p[0])+id%p[0];
    float4 v=z[id];
    for (uint k=1; k<5; k+=2) {
        uint r=j+p[k];
        if (p[k+1]==1u) out[r]=v;
        if (p[k+1]==2u) out[r]+=v;
        if (p[k+1]==3u) out[r]-=v;
    }
}
"""


def stream_params(n, g):
    base = offsets(n, 1, 4)
    select = [n//8]
    add = [n//8]
    for row in (LEFT[g], RIGHT[g]):
        other = row[1] if len(row) > 1 else 0
        select.extend([base[row[0]-1], base[abs(other)-1] if other else 0,
                       0 if not other else 1 if other > 0 else 2])
    for j, row in enumerate(OUT):
        if g+1 in row or -g-1 in row:
            add.extend([base[j], 1 if row[0] == g+1 else 2 if g+1 in row else 3])
    assert len(add) in (3, 5)
    return select, add + [0]*(5-len(add))


def dispatch(name, threads, buffers, params=None):
    stage = dict(name=name, threads=threads, buffers=buffers, source="standard.metal")
    if params is not None:
        stage["params"] = params
    return stage


def build(n):
    """Return Metal source after the shared header, stages, scratch byte sizes."""
    if not isinstance(n, int) or not 128 <= n <= 8192 or n & (n-1):
        raise ValueError("expected a power of two from 128 through 8192")
    depth = n.bit_length()-4
    outer = max(0, depth-8)
    # Limit small runs' working sets too. At most 49 batches at full size.
    if n == 2048:
        outer = 1
    body = depth-outer-2
    steps = [1]*(body % 2) + [2]*(body//2)
    source = [leaf()] + ([STREAM] if outer else [])
    space = {}
    io = [["a", "b", "out"]]
    for i in range(outer):
        io.append([f"std_{c}{i}" for c in "abc"])
        space.update(dict.fromkeys(io[-1], 4*(n >> (i+1))**2))

    # At alternate expansions both sources fit in the future product
    # buffer, since two levels grow each operand by 49/16 > 2.
    x, y, z = "std_x", "std_y", "std_z"
    m, count = n >> outer, 1
    src = io[-1][:2]
    expand, fold = [], []
    last = len(steps)-1
    for i, levels in enumerate(steps):
        together = (last-i) % 2
        dst = [z, z] if together else [x, y]
        small = m >> levels
        for slot in range(3):
            name = f"std_map_{i}_{slot}"
            source.append(stage_map(name, m, levels, count, slot,
                                    int(slot == 1 and src[1] == z),
                                    int(slot == 1 and together)))
            if slot < 2:
                expand.append(dispatch(name, count*small**2//4, [src[slot], dst[slot]]))
            else:
                before = x if together else z
                after = io[-1][2] if i == 0 else (z if together else x)
                fold.append(dispatch(name, count*small**2//2, [before, after]))
        m, count, src = small, count*7**levels, dst
    assert m == 32 and src == [x, y]
    space.update(dict.fromkeys((x, y, z), 4*count*m*m))
    inner = expand + [dispatch("std_leaf", count*32, [x, y, z])] + fold[::-1]
    stages = []

    def descend(i):
        if i == outer:
            stages.extend(dict(s, buffers=s["buffers"].copy()) for s in inner)
            return
        side = n >> i
        for g in range(7):
            select, add = stream_params(side, g)
            stages.append(dispatch("std_split", side*side//16, io[i][:2]+io[i+1][:2], select))
            descend(i+1)
            stages.append(dispatch("std_add", side*side//16, [io[i+1][2], io[i][2]], add))

    descend(0)
    assert 7**outer * count * 49 == 7**depth
    assert sum(space.values()) <= 1.8*2**30
    return "\n".join(source), stages, space
