"""CPU regression for W16 input wire elimination. Run python3 -B test_wires.py.

Requires NumPy. Trace the real sparse_join launches with symbolic buffers,
then evaluate one independent FP32 lane of every tile in blocks 0 and 31.
This checks the emitted tables and addressing without compiling CUDA.
"""
from hashlib import sha256
from inspect import getclosurevars
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import wires
import sparse_join
import stream
from audit_grid import schedule


class Host:
    """Keep the map tables, but use zero-stride views for device workspaces."""
    cuda = SimpleNamespace(runtime=SimpleNamespace(memGetInfo=lambda: (1 << 40, 1 << 40)))

    @staticmethod
    def empty(shape, dtype='f'):
        return np.broadcast_to(np.empty(1, dtype), shape)

    @staticmethod
    def asarray(a, *, blocking, **kw):
        return np.asarray(a, **kw)

    @staticmethod
    def RawKernel(code, name):
        return SimpleNamespace(name=name)

    @staticmethod
    def RawModule(code):
        return SimpleNamespace(compile=lambda: None,
                               get_function=lambda name: Host.RawKernel(code, name))


def trace(plan):
    blocks = [Host.empty((n, 2048, 2048)) for n in (32, 32, 48)]
    groups = schedule.geometry(16, schedule.SEEDS[0])[3]
    run, _ = sparse_join.build(Host, np, *blocks, groups, plan)
    calls = getclosurevars(run).nonlocals["calls"]
    return calls[:next(i for i, call in enumerate(calls) if call[0].name == "fused")]


def csr(x, ptr, col, scale):
    """Match stream.apply, including the first term and left-to-right adds."""
    values = x[np.abs(col)-1]
    np.negative(values, out=values, where=col < 0)
    if not np.isscalar(scale):
        np.multiply(values, scale, out=values, where=scale != 1)
    size = np.diff(ptr)
    assert size.min() > 0
    result = values[ptr[:-1]]
    for k in range(1, size.max()):
        active = size > k
        result[active] += values[ptr[:-1][active]+k]
    return result


def gather(x, table):
    """Match the terminal int4 gather, including sign and right padding."""
    assert (table[:, 0] != 0).all()
    for k, col in enumerate(table.T):
        active = col != 0
        keys = col[active]
        terms = x[np.abs(keys)-1]
        terms[keys < 0] *= -1
        if k == 0:
            result = terms
        else:
            assert (table[active, k-1] != 0).all()
            result[active] += terms
    return result


def check_stack(original, compact, slot, member, side):
    assert compact[0] is original[0]
    _, pool, loc, q, transpose = original[0][3]
    assert q == 512 and not transpose
    width = int(q)**2
    x = np.random.default_rng(134 + side + 2*member).standard_normal(width, dtype='f4')
    x[::32], x[1::32] = 0., -0.
    reference = x[loc]
    for _, _, _, args in original[1:]:
        reference = csr(reference, *args[2:5])

    # Poison other blocks and unwritten banks to expose bad offsets.
    bank = np.full(pool.size//16, np.nan, dtype='f4')
    bank[member*width:(member+1)*width] = x[loc]
    rows = ops = high = 0
    for kernel, grid, block, args in compact[1:]:
        src, dst = args[:2]
        assert src is pool and grid[1] == 32 and block == (256,)
        final = dst is original[-1][3][1]
        if kernel.name == 'apply':
            ptr, col, scale, n, pitch, out, offset = args[2:]
            assert pitch == width and grid[0] == (n*16+255)//256
            value = csr(bank[member*pitch:], ptr, col, scale)
            ops += len(col)-int(n)
            if not np.isscalar(scale):
                ops += int(np.count_nonzero(scale != 1))
            if final:
                assert out == n and offset == 0
            else:
                assert dst is pool and out == width and offset % width + n <= width
                assert np.abs(col).max() <= offset
                pos = member*out + offset
                assert np.isnan(bank[pos:pos+n]).all()
                bank[pos:pos+n] = value
                high = max(high, int(31*out + offset + n))
        else:
            assert kernel.name == 'gather_stars' and final
            table, n, pitch = args[2:]
            assert pitch == width and grid[0] == (n*4+255)//256
            value = gather(bank[member*pitch:], table)
            ops += np.count_nonzero(table)-int(n)
        assert len(value) == n and np.isfinite(value).all()
        rows += int(n)
    assert final and len(value) == slot['stars_per_block'] == 3_420_706
    np.testing.assert_array_equal(value.view('u4'), reference.view('u4'))
    skipped = sum(int(call[3][5]) for call in original[1:]) - rows
    assert skipped == slot['copies_skipped_per_block'] == (2_955_488, 2_756_584)[side]
    assert ops == slot['retained_ops_per_lane'] == (9_290_408, 9_644_772)[side]
    assert high*64 == slot['pool_high_water_bytes'] == (1_594_348_928, 2_133_550_720)[side]
    assert slot['blocks'] == 32 and slot['logical_bytes_eliminated'] == skipped*2*32*16*4


def stacks(calls):
    split, = [i for i, call in enumerate(calls) if i and call[0].name == 'layout']
    return calls[:split], calls[split:]


def test_wires():
    plan = stream.plan(16)
    before = trace(plan)
    del plan['slabs']
    for vector in (True, False):
        calls, info = wires.inputs(Host, np, plan, before, vector=vector)
        assert len(before) == info['original_calls'] == 22
        assert len(calls) == info['calls'] == 24
        assert sum(c[0].name == 'gather_stars' for c in calls) == 2*int(vector)
        digest = sha256()
        size = 0
        for kernel, _, _, args in calls:
            if kernel.name != 'layout':
                for table in args[2:]:
                    if isinstance(table, np.ndarray):
                        digest.update(table)
                        size += table.nbytes
        assert digest.hexdigest() == info['table_sha256']
        assert size == info['extra_allocated_bytes'] == (127_851_408 if vector else 137_608_360)
        assert info['extra_numerical_bytes'] == 0
        assert info['replaced_table_bytes'] == 191_563_984
        assert info['table_bytes_delta'] == size - info['replaced_table_bytes']
        assert info['logical_bytes_eliminated'] == 23_396_646_912
        for side, (original, compact) in enumerate(zip(stacks(before), stacks(calls))):
            for member in (0, 31):
                check_stack(original, compact, info['slots'][side], member, side)
        print(f"vector={vector} passed both input stacks, blocks 0 and 31, "
              f"all 3,420,706 stars bitwise equal per lane, {size:,} table bytes")


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit("Enable assertions")
    test_wires()
