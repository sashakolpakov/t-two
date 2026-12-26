"""Tile W16 input gathers while preserving the original flat star addresses.

The five digits of a star include the one surviving digit of the input's
omitted pair. Changing this digit changes all four sources. Group first by
this digit, then by tiles in the four remaining dimensions. Within each
orientation adjacent stars usually reuse one source along each of those
four axes. A run of eight rows lets one warp issue a contiguous 512-byte
store. Only the host-prepared table and order of independent rows change.

Run python3 -B input_tiling.py for the NumPy-only regression.
"""
from hashlib import sha256

import wires


TILED = r"""
extern "C" __global__ void tiled_stars(const float4* __restrict__ x,
    float4* __restrict__ y, const int4* __restrict__ table,
    const int* __restrict__ runs, int rows, int pitch) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=4*rows) return;
    int out=runs[i/(4*RUN)]*(4*RUN)+i%(4*RUN);
    int4 t;
#if STREAMING
    asm("ld.global.cs.v4.s32 {%0,%1,%2,%3}, [%4];"
        : "=r"(t.x), "=r"(t.y), "=r"(t.z), "=r"(t.w) : "l"(table+i/4));
#else
    t=table[i/4];
#endif
    int j=i%4;
    const float4 *input=x+blockIdx.y*pitch*4;
    float4 s=wire_read(input,t.x,j);
    if (t.y) wire_add(s,wire_read(input,t.y,j));
    if (t.z) wire_add(s,wire_read(input,t.z,j));
    if (t.w) wire_add(s,wire_read(input,t.w,j));
    float4 *dst=y+blockIdx.y*rows*4+out;
#if STREAMING
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "f"(s.x), "f"(s.y), "f"(s.z), "f"(s.w) : "memory");
#else
    *dst=s;
#endif
}
"""


def order(np, side, n, run, tile):
    """Sort full runs by their central row. Leave a short tail in place."""
    import stream
    lookup, rows = stream.projections(16, side)
    assert n == rows == 3_420_706 and side in (0, 1)
    live = np.concatenate([np.flatnonzero(k) for k in lookup]).astype('i4')
    split = np.count_nonzero(lookup[0])
    nr, tail = divmod(n, run)
    mid = np.arange(nr, dtype='i4')*run + run//2
    digits = stream.digits(live[mid], 5, 18)
    key = (mid >= split).astype('i4')*18 + digits.pop(2*side)
    for d in digits:
        key = key*((18+tile-1)//tile) + d//tile
    runs = np.argsort(key, kind='stable').astype('i4')
    if tail:
        runs = np.append(runs, np.int32(nr))
    return runs


class _HostTables:
    """Delay the small table uploads until the final row order is known."""
    @staticmethod
    def asarray(v, blocking):
        return v

    @staticmethod
    def RawKernel(source, name):
        from types import SimpleNamespace
        return SimpleNamespace(name=name)


def inputs(cp, np, plan, before, run=8, tile=6, left=True, streaming=False):
    """Use in place of wires.inputs. Set left=False to retile only B."""
    if run not in (1, 2, 4, 8, 16, 32, 64) or not 1 <= tile <= 18:
        raise ValueError("run must be a power of two through 64, tile in 1..18")
    calls, info = wires.inputs(_HostTables, np, plan, before)
    defines = f"#define RUN {run}\n#define STREAMING {int(streaming)}\n"
    kernel = cp.RawKernel(defines + wires.GATHER + TILED, "tiled_stars")
    digest = sha256()
    allocated = side = 0

    def upload(table):
        nonlocal allocated
        if not isinstance(table, np.ndarray):
            return table
        digest.update(table)
        allocated += table.nbytes
        return cp.asarray(table, blocking=True)

    for i, (fn, grid, block, args) in enumerate(calls):
        if fn.name == 'layout':
            continue
        # The first two arguments are existing device buffers, including
        # when those are symbolic array views in the CPU validation.
        if fn.name == 'gather_stars':
            pool, target, table, rows, pitch = args
            if side == 1 or left:
                runs = order(np, side, int(rows), run, tile)
                length = int(rows)//run*run
                packed = np.empty_like(table)
                packed[:length].reshape(-1, run, 4)[:] = (
                    table[:length].reshape(-1, run, 4)[runs[:length//run]])
                packed[length:] = table[length:]
                args = pool, target, packed, runs, rows, pitch
                fn = kernel
            else:
                fn = cp.RawKernel(wires.GATHER, 'gather_stars')
            side += 1
        calls[i] = fn, grid, block, args[:2]+tuple(map(upload, args[2:]))
    assert side == 2
    info.update(run=run, tile=tile, left=left, streaming=streaming,
                run_table_bytes=allocated-info['extra_allocated_bytes'],
                extra_allocated_bytes=allocated,
                table_bytes_delta=allocated-info['replaced_table_bytes'],
                table_sha256=digest.hexdigest())
    return calls, info


def check():
    """Undo the emitted scatter, then compare all FP32 stars to stream.apply."""
    import test_wires as test
    import numpy as np
    import stream
    plan = stream.plan(16)
    before = test.trace(plan)
    del plan['slabs']
    for run, tile, left in ((8, 6, True), (2, 6, True), (64, 18, False)):
        calls, info = inputs(test.Host, np, plan, before, run, tile, left)
        expected = (1+int(left))*4*((3_420_706+run-1)//run)
        assert info['run_table_bytes'] == expected
        assert info['extra_allocated_bytes'] == 127_851_408 + expected
        for side, (old, new) in enumerate(zip(test.stacks(before), test.stacks(calls))):
            fn, grid, block, args = new[-1]
            if side or left:
                assert fn.name == 'tiled_stars'
                x, y, packed, runs, n, pitch = args
                row = np.arange(n, dtype='i4')
                dst = runs[row//run]*run + row%run
                assert np.array_equal(np.sort(dst), row)
                table = np.empty_like(packed)
                table[dst] = packed
                new[-1] = (test.Host.RawKernel('', 'gather_stars'), grid, block,
                           (x, y, table, n, pitch))
            for member in (0, 31):
                test.check_stack(old, new, info['slots'][side], member, side)
        print(f"run={run} tile={tile} left={left} both inputs bitwise equal, "
              f"{expected:,} extra table bytes")


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit("Enable assertions")
    check()
