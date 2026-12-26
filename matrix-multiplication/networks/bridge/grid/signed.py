"""Depth-first shared signed Strassen for dense or permuted-cycle products.

All arrays hold contiguous row-major FP32 squares. A leading prefix visits
one gate at a time, updating each output quadrant in formula order. Below
the prefix each pass packs one or two levels of all remaining gates.
Every intermediate has a single owner. A leaf sums its one or two paths
before recovery. No matrix, index or temporary allocation occurs in run().
"""
from itertools import product

# Signed 1-based indices. Slots are A, B and the four product quadrants.
LEFT = ((1,4), (3,4), (1,), (4,), (1,2), (-1,3), (2,-4))
RIGHT = ((1,4), (1,), (2,-4), (-1,3), (4,), (1,2), (3,4))
OUT = ((1,4,-5,7), (3,5), (2,4), (1,-2,3,6))
THREADS = 256


def expression(row, names):
    return ''.join(('+' if r > 0 else '-') + names[abs(r)-1] for r in row)


def schedule(size, depth, counts):
    """Choose the smallest streamed prefix fitting the scratch allowance."""
    if depth < 0 or size < 1 or size % 2**depth:
        raise ValueError("depth must divide the block into integral leaves")
    if counts[0] != counts[1] or min(counts) <= 0:
        raise ValueError("expected equally many nonempty left and right blocks")
    cap = (6 if counts == (1,1,1) else 12) * 2**30
    for prefix in range(depth+1):
        tail = depth-prefix
        # Start with a single stage when the tail depth is odd.
        steps = [0]*prefix + [1]*(tail%2) + [2]*(tail//2)
        side, gates, layers = size, 1, []
        for step in steps:
            side //= 2**(step or 1)
            gates *= 7**step
            layers.append((step, side, gates))
        scratch = 4*sum(counts)*sum(u*u*g for _,u,g in layers) + 16*counts[2]
        if scratch <= cap:
            return layers, scratch
    raise MemoryError("even full depth-first traversal exceeds the scratch allowance")


def path_table(groups, counts):
    """Destinations are overwritten once and may have one additional summand."""
    na,nb,nc = counts
    table = [[-1]*4 for _ in range(nc)]
    if len(groups) not in (1,2):
        raise ValueError("expected one or two sparse reduction passes")
    for pass_id, group in enumerate(groups):
        for i,j,o in group:
            if not (0 <= i < na and 0 <= j < nb and 0 <= o < nc):
                raise ValueError("invalid path")
            dest = table[o]
            if dest[2*pass_id] >= 0:
                raise ValueError("two writes in one pass")
            dest[2*pass_id:2*pass_id+2] = [i,j]
    if any(t[0] < 0 for t in table):
        raise ValueError("missing destination")
    return table


def offsets(levels, u):
    """Outer quadrant first. Each offset is in the original row-major square."""
    size = (1<<levels)*u
    for address in product(range(4),repeat=levels):
        yield sum(((r//2)*size+r%2)*(size>>(k+1)) for k,r in enumerate(address))


def maps(step, u, gates, counts):
    """Build two straight-line kernels. The argument g selects streamed gates."""
    levels = step or 1
    leaves = 7**step
    width = (1<<levels)*u
    tag = f"{step}_{u}"
    slots = list(offsets(levels,u))
    def start(label, blocks, args):
        n = blocks*(gates//leaves)*u*u
        return [f'extern "C" __global__ void {label}_{tag}({args}, int g) {{',
                f'  unsigned long long i=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;',
                f'  if (i >= {n}ULL) return;',
                f'  unsigned long long b=i/{u*u}, d=i%{u*u};',
                f'  unsigned long long p=b*{width*width}ULL+d/{u}*{width}+d%{u};',
                f'  unsigned long long v=b*{leaves*u*u}ULL+d;']
    pre = start("pack", counts[0], "const float* a,const float* b0,float* x,float* y")
    post = start("recover", counts[2], "const float* z,float* c")
    rec = [f'c[p+{d}]' for d in slots]
    if not step:
        pre.append('switch (g) {')
        post.append('switch (g) {')
        for gate in range(7):
            pre.append(f'case {gate}:')
            post.append(f'case {gate}:')
            for j,row in enumerate(OUT):
                for k,r in enumerate(row):
                    if abs(r)==gate+1:
                        op = ('=' if k==0 else '+=' if r>0 else '-=')
                        assert k or r>0
                        post.append(f'  {rec[j]} {op} z[v];')
            for name,dst,code in (('a','x',LEFT),('b0','y',RIGHT)):
                inputs = [f'{name}[p+{d}]' for d in slots]
                pre.append(f'  {dst}[v]={expression(code[gate],inputs)};')
            pre.append('  break;')
            post.append('  break;')
        pre.append('}')
        post.append('}')
    else:
        for name,dst,code in (('a','x',LEFT),('b0','y',RIGHT)):
            pre.append('{')
            for i,d in enumerate(slots):
                pre.append(f'float f{i}={name}[p+{d}];')
            if levels==2:
                for h in range(4):
                    cells=[f'f{4*v+h}' for v in range(4)]
                    for gid,row in enumerate(code):
                        pre.append(f'float t{gid}_{h}={expression(row,cells)};')
            for outer in range(7**(levels-1)):
                src=[f't{outer}_{h}' if levels==2 else f'f{h}' for h in range(4)]
                for j,row in enumerate(code):
                    pre.append(f'{dst}[v+{(7*outer+j)*u*u}]={expression(row,src)};')
            pre.append('}')
        if levels==2:
            for outer in range(7):
                src=[f'z[v+{(7*outer+j)*u*u}]' for j in range(7)]
                for h,row in enumerate(OUT):
                    post.append(f'float t{outer}_{h}={expression(row,src)};')
        for h in range(4**(levels-1)):
            src=[f't{j}_{h}' if levels==2 else f'z[v+{j*u*u}]' for j in range(7)]
            for j,row in enumerate(OUT):
                post.append(f'{rec[j*4**(levels-1)+h]}={expression(row,src)};')
    return '\n'.join(pre+['}']+post+['}'])


def multiply(u, gates, nc):
    """One thread per pair of rows in a column for the small square leaves."""
    rows = 2 if u%2==0 else 1
    per_block = gates*u*u
    code = ['extern "C" __global__ void multiply(const float* a,const float* b,float* c,const int* path) {',
            '  unsigned long long i=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;',
            f'  if (i >= {nc*per_block//rows}ULL) return;',
            f'  unsigned long long o=i/{per_block//rows}ULL;',
            f'  unsigned long long g=(i%{per_block//rows}ULL)/{u*u//rows}*{u*u};',
            f'  int j=i%{u}, r=(i/{u})%{u//rows};',
            f'  const unsigned long long pitch={per_block}ULL;']
    for p in range(rows):
        code.append(f'  float sum{p};')
    for k in (0,1):
        code.append('  {' if not k else '  if (path[4*o+2]>=0) {')
        code += [f'  const float* left=a+pitch*path[4*o+{2*k}]+g+r*{u};',
                 f'  const float* right=b+pitch*path[4*o+{2*k+1}]+g+j;']
        for p in range(rows):
            code.append(f'  float acc{p}=left[{p*u*u//rows}]*right[0];')
        code += ['  #pragma unroll' if u<=16 else '  #pragma unroll 4',
                 f'  for(int t=1;t<{u};++t) {{']
        for p in range(rows):
            code.append(f'    acc{p}+=left[{p*u*u//rows}+t]*right[t*{u}];')
        code.append('  }')
        for p in range(rows):
            code.append(f'  sum{p} {"+=" if k else "="} acc{p};')
        code.append('  }')
    for p in range(rows):
        code.append(f'  c[o*pitch+g+r*{u}+j+{p*u*u//rows}]=sum{p};')
    return '\n'.join(code+['}']),nc*per_block//rows


def program(size,depth,counts):
    layers,amount = schedule(size,depth,counts)
    sources = [maps(step,u,g,counts) for step,u,g in layers]
    leaf_code,threads = multiply(size>>depth, layers[-1][2] if layers else 1, counts[2])
    return '\n'.join(sources+[leaf_code]),layers,amount,threads


def build(cp,np,a,b,c,groups,depth):
    """Return (run, workspace_bytes) for distinct contiguous FP32 CuPy arrays."""
    arrays = (a,b,c)
    counts = tuple(len(t) for t in arrays)
    size = a.shape[-1]
    if any(t.shape != (len(t),size,size) or t.dtype != np.float32 or
           not t.flags.c_contiguous for t in arrays):
        raise ValueError("expected contiguous FP32 squares")
    code,layers,amount,threads = program(size,depth,counts)
    table = cp.asarray(path_table(groups,counts),dtype=np.int32)
    arena = cp.empty((amount-table.nbytes)//4,dtype=np.float32)
    module = cp.RawModule(code=code)
    buffers = [arrays]
    calls = []
    offset = 0
    for step,u,gates in layers:
        data = []
        for blocks in counts:
            n = blocks*gates*u*u
            data.append(arena[offset:offset+n])
            offset += n
        buffers.append(tuple(data))
    assert offset == arena.size

    def emit(name,n,args):
        fn = module.get_function(name)
        calls.append((fn,((n+THREADS-1)//THREADS,),(THREADS,),args))

    def recurse(index):
        aa,bb,cc = buffers[index]
        if index==len(layers):
            emit("multiply",threads,(aa,bb,cc,table))
            return
        step,u,g = layers[index]
        x,y,z = buffers[index+1]
        tag = f"{step}_{u}"
        work = u*u*(g//7**step)
        for gate in range(1 if step else 7):
            which = np.int32(gate)
            emit("pack_"+tag,counts[0]*work,(aa,bb,x,y,which))
            recurse(index+1)
            emit("recover_"+tag,counts[2]*work,(z,cc,which))

    recurse(0)

    def run():
        for kernel,grid,block,args in calls:
            kernel(grid,block,args)
    return run, amount
