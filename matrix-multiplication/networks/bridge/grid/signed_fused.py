"""Dense Strassen with a single CUDA block for each last-level parent.

The prefix streams one gate at a time. Subsequent passes expand one or
two levels as in signed.py. The last split, seven leaf products and all
four output quadrants share a block. There is no global leaf materialization.
"""
import signed

DENSE = (1, 1, 1)
CAP = 3_000_000_000


def schedule(size, depth):
    """Reserve one final split for the fused kernel. Bound other FP32 arrays."""
    if depth < 1 or size % (1 << depth) or not 1 <= (size >> depth) <= 16:
        raise ValueError("expected at least one split and integral leaves of side 1..16")
    for prefix in range(depth):
        tail = depth-1-prefix
        steps = [0]*prefix + [1]*(tail % 2) + [2]*(tail//2)
        layers = []
        side, gates = size, 1
        for step in steps:
            side >>= step or 1
            gates *= 7**step
            layers.append((step, side, gates))
        amount = 12*sum(g*u*u for _, u, g in layers)
        if amount <= CAP:
            assert side == 2*(size >> depth) and gates*7**prefix == 7**(depth-1)
            return layers, amount
    raise MemoryError("depth-first prefix exceeds the dense scratch limit")


def last_level(u):
    """Use the same signed expressions and left-to-right sums as the outer maps."""
    header = ['extern "C" __global__ void fused(const float* a, const float* b, float* c) {',
              f'    __shared__ float x[7][{u*u}], y[7][{u*u}];',
              f'    const int i=threadIdx.x, r=i/{u}, j=i%{u};',
              f'    const unsigned long long p=blockIdx.x*{4*u*u}ULL+r*{2*u}+j;']
    offsets = list(signed.offsets(1,u))
    prepare = []
    for name, bank, rows in (("a","x",signed.LEFT), ("b","y",signed.RIGHT)):
        values = [f"{name}{k}" for k in range(4)]
        for value, offset in zip(values, offsets, strict=True):
            prepare.append(f"    const float {value}={name}[p+{offset}];")
        for h, row in enumerate(rows):
            prepare.append(f"    {bank}[{h}][i]={signed.expression(row,values)};")
    # One thread per (row, column) in all seven leaves. Broadcast reads
    # from the two shared banks supply each input form to all consumers.
    acc = [f"s{h}" for h in range(7)]
    compute = [f"    float {v}=x[{h}][r*{u}]*y[{h}][j];" for h,v in enumerate(acc)]
    compute += ["    #pragma unroll", f"    for (int k=1;k<{u};++k) {{"]
    compute += [f"        {v}+=x[{h}][r*{u}+k]*y[{h}][k*{u}+j];" for h,v in enumerate(acc)]
    compute.append("    }")
    for row, offset in zip(signed.OUT, offsets, strict=True):
        compute.append(f"    c[p+{offset}]={signed.expression(row,acc)};")
    return "\n".join(header + prepare + ["    __syncthreads();"] + compute + ["}"])


def program(size, depth):
    layers, amount = schedule(size, depth)
    source = [signed.maps(step, u, g, DENSE) for step, u, g in layers]
    source.append(last_level(size >> depth))
    return "\n".join(source), layers, amount


def build(cp, np, a, b, c, groups, depth):
    """Return a reusable zero-argument call and explicit GPU scratch in bytes."""
    arrays = a,b,c
    n = a.shape[-1]
    if any(x.shape != (1,n,n) or x.dtype != np.float32 or
           not x.flags.c_contiguous for x in arrays):
        raise ValueError("expected one contiguous dense FP32 square per operand")
    if signed.path_table(groups,DENSE) != [[0,0,-1,-1]]:
        raise ValueError("expected a single dense path")
    source, layers, amount = program(n,depth)
    module = cp.RawModule(code=source)
    kernels = {"fused":module.get_function("fused")}
    arena = cp.empty(amount//4,dtype=np.float32)
    buffers = [arrays]
    pos = 0
    for step,u,g in layers:
        for name in ("pack","recover"):
            label = f"{name}_{step}_{u}"
            kernels[label] = module.get_function(label)
        span = g*u*u
        buffers.append(tuple(arena[pos+j*span:pos+(j+1)*span] for j in range(3)))
        pos += 3*span
    assert pos == arena.size

    calls = []
    leaf = n >> depth
    threads = signed.THREADS

    def recurse(level):
        aa,bb,cc = buffers[level]
        if level == len(layers):
            parents = layers[-1][2] if layers else 1
            calls.append((kernels["fused"], (parents,), (leaf*leaf,), (aa,bb,cc)))
            return
        step,u,g = layers[level]
        x,y,z = buffers[level+1]
        work = u*u*(g//7**step)
        grid = ((work+threads-1)//threads,)
        for gate in range(1 if step else 7):
            which = np.int32(gate)
            calls.append((kernels[f"pack_{step}_{u}"],grid,(threads,),(aa,bb,x,y,which)))
            recurse(level+1)
            calls.append((kernels[f"recover_{step}_{u}"],grid,(threads,),(z,cc,which)))

    recurse(0)

    def run():
        for kernel,grid,block,args in calls:
            kernel(grid,block,args)
    return run, amount
