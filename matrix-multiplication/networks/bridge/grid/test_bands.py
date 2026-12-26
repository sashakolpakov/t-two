"""CPU check of the stripe schedule. Run python3 -B test_bands.py with NumPy.

Capture the actual launch arguments without compiling CUDA. Compare each
live gate with the six original projections and each resumed reduction with
the ordered, signed CSR row it replaces. Counts refer to useful arithmetic.
"""
import numpy as np

import bands
import dense
import stream
from test_stream import points


class Capture:
    """Record a build with host arrays. Keep views to check sliced CSR pointers."""
    empty = staticmethod(np.empty)

    @staticmethod
    def asarray(v, dtype, blocking):
        return np.asarray(v, dtype=dtype)

    def RawModule(self, code):
        self.calls = []
        return self

    def compile(self):
        pass

    def get_function(self, name):
        def record(grid, block, args):
            assert grid[0] > 0 and block == (256,)
            self.calls.append((name, grid[0], args))
        return record


def check_segments(step, cuts, pieces):
    """Undo the two local offsets, consuming a prefix of each original row."""
    assert step.scale is None and len(pieces) == cuts.shape[1]-1
    span = int(np.diff(cuts).max())
    cursor = step.ptr[:-1].copy()
    ops = 0
    for band, (dest, ptr, col) in enumerate(pieces):
        rows = np.abs(dest)-1
        lengths = np.diff(ptr)
        assert ptr[0] == 0 and ptr[-1] == len(col) and len(lengths) == len(rows)
        assert np.all(lengths > 0) and np.all(np.diff(rows) > 0)
        assert rows.min() >= 0 and rows.max() < step.rows
        np.testing.assert_array_equal(dest > 0, cursor[rows] == step.ptr[rows])
        assert np.all(cursor[rows]+lengths <= step.ptr[rows+1])
        slot, offset = np.divmod(np.abs(col)-1, span)
        assert slot.min() >= 0 and slot.max() < 2
        address = cuts[slot, band]+offset
        assert np.all(address < cuts[slot, band+1])
        source = np.arange(len(col)) + np.repeat(cursor[rows]-ptr[:-1], lengths)
        np.testing.assert_array_equal(np.sign(col)*address, step.col[source])
        cursor[rows] += lengths
        # Only the first segment of a row gets a free initial assignment.
        ops += len(col)-int(np.count_nonzero(dest > 0))
    np.testing.assert_array_equal(cursor, step.ptr[1:])
    assert ops == step.ops == len(step.col)-step.rows
    return ops


def check_stripes(plan, cuts, calls, area):
    """Each side computes every star once. X0 persists across all bands."""
    d = plan['t']+2
    expected = []
    for axis, (lookup, ends) in enumerate(zip(plan['lookups'], cuts, strict=True)):
        for stripe, low, high in zip(lookup.reshape(d, -1), ends[:-1], ends[1:], strict=True):
            np.testing.assert_array_equal(stripe[stripe > 0], np.arange(low, high))
        if axis%2:
            assert cuts[axis-1, 0] == 1 and cuts[axis-1, -1] == ends[0]
            assert ends[-1]-1 == plan['sizes'][axis//2]
    xs = int(cuts[0, -1])-1
    ys = int(np.diff(cuts[2:4]).max())
    banks = next(args[:2] for name, _, args in calls if name == 'points')
    expected.append((0, 0, xs, 0))
    for j in range(d):
        for axis in (1, 2, 3):
            lo, hi = cuts[axis, j:j+2]-1
            if hi > lo:
                expected.append((axis//2, lo, hi, (0, xs, 0, ys)[axis]))
    seen = []
    for name, blocks, args in calls:
        if name != 'apply':
            continue
        src, dst, ptr, col, _, count, size, _, _ = args
        assert len(src) >= size*area and len(dst) >= count*area
        assert not np.shares_memory(src[:size*area], dst[:count*area])
        assert blocks == (count*area+255)//256
        for s in (0, 1):
            last = plan['layers'][s][-1]
            if np.shares_memory(col, last.col):
                lo = len(last.ptr)-len(ptr)
                np.testing.assert_array_equal(ptr, last.ptr[lo:])
                offset = dst.ctypes.data-banks[s].ctypes.data
                block, rem = divmod(offset, area*dst.itemsize)
                assert not rem
                seen.append((s, lo, lo+count, block))
    assert seen == expected


def check_gates(p, cuts, calls, area, m):
    """Compare kernel lookup and rebasing with explicit deletion of each digit."""
    t, d = p['t'], p['t']+2
    digits = points(t).astype(int)
    gates = np.ravel_multi_index(tuple(digits), (d,)*6)
    assert len(gates) == stream.heavy.cost(t)[1]
    weights = np.asarray(stream.heavy.medium(t, m))
    signs = np.prod(np.sign(weights[digits]), axis=0)
    expected = []
    for j, lookup in enumerate(p['lookups']):
        k = d**(5-j)
        expected.append(lookup[(gates//(k*d))*k+gates%k])
    expected = np.stack(expected)
    pos = 0
    additions = [0, 0, 0]
    schedule = [(name, grid, args) for name, grid, args in calls
                if name in ('points', 'recover', 'resume')]
    assert [x[0] for x in schedule] == (['points', 'recover']*d+['resume'])*d
    it = iter(schedule)
    for band in range(d):
        lo, hi = cuts[:, band]-1, cuts[:, band+1]-1
        written = []
        for start in range(band*d**3, (band+1)*d**3, d*d):
            _, blocks, args = next(it)
            x, y, piece, meta, live, *tail = args
            lut = tail[:4]
            first, n, xb, yb, yc, xs, ys = tail[4:]
            assert (first, n) == (start, d*d) and blocks == (d**4*32+255)//256
            assert (xb, yb, yc) == tuple(lo[1:4]) and xs == cuts[0, -1]-1
            assert ys == np.diff(cuts[2:4]).max()
            prefix = meta[first:first+n]
            key = np.abs(prefix[:, 0])-1
            row, h = np.nonzero(live[key])
            ix = slice(pos, pos+len(row))
            local = row*d*d+h
            np.testing.assert_array_equal(gates[ix], first*d*d+local)
            for axis, (lookup, shift, base, bank) in enumerate(zip(
                    lut, (0, xb, yb, yc), (0, xs, 0, ys), (x, x, y, y), strict=True)):
                addresses = lookup[prefix[row, axis+1]*d*d+h]
                # Reverse the local address through the actual projected intervals.
                labels = np.zeros(len(bank)//area+1, dtype=int)
                left, right = (0, xs) if axis == 0 else (lo[axis], hi[axis])
                labels[base+1:base+1+right-left] = np.arange(left+1, right+1)
                packed = np.where(addresses, addresses+base-shift, 0)
                assert np.all(packed >= 0)
                np.testing.assert_array_equal(labels[packed], expected[axis, ix])
            for s in (0, 1):
                pair = expected[2*s:2*s+2, ix]
                assert np.all(pair.any(axis=0))
                additions[s] += int(pair.all(axis=0).sum())

            _, blocks, args = next(it)
            src, z, meta2, cols, z0, z1, begin, length, zb, zc, zs = args
            assert src is piece and meta2 is meta and (begin, length) == (first, n)
            assert (zb, zc) == tuple(lo[4:]) and zs == np.diff(cuts[4:]).max()
            assert len(piece) == d**4*area and len(z) == 2*zs*area
            assert blocks == (2*d**3*area+255)//256
            for bit, (lookup, shift) in enumerate(((z0, zb), (z1, zc))):
                table = cols[key, bit]
                ids = lookup.reshape(-1, d)[first:first+n]
                np.testing.assert_array_equal(ids > 0, table[:, :, 0] > 0)
                packed = ids[ids > 0]+bit*zs-shift
                assert np.all((packed > bit*zs) & (packed <= (bit+1)*zs))
                written.extend(packed)
                r, j, k = np.nonzero(np.arange(d) < table[:, :, :1])
                edge = table[r, j, k+1]
                target = r*d*d+np.abs(edge)-1
                got = np.zeros(d**4, dtype=int)
                got[target] = ids[r, j]*np.sign(edge)*np.sign(prefix[r, 0])
                assert np.count_nonzero(got) == len(edge)
                np.testing.assert_array_equal(got[local], expected[4+bit, ix]*signs[ix])
                assert np.count_nonzero(got[local]) == len(edge)
                additions[2] += len(edge)-len(packed)
            pos += len(row)
        _, blocks, (bank, acc, dest, _, _, count) = next(it)
        assert bank is z and not np.shares_memory(bank, acc)
        assert count == len(dest) and blocks == (count*area+255)//256
        targets = np.concatenate([bit*zs+np.arange(1, hi[4+bit]-lo[4+bit]+1) for bit in (0, 1)])
        np.testing.assert_array_equal(np.sort(written), targets)
    assert pos == len(gates)
    return pos, additions


def check_chunk():
    """Two stripes and both Z banks across the 250,000-row packing boundary."""
    n = 250003
    cuts = np.array([[1, 3, 4], [4, 5, 7]], dtype='i')
    col = np.resize(np.array([1, -2, 3, 4, -5, -6], dtype='i'), 3*n)
    step = stream.Map(6, np.arange(0, 3*n+1, 3, dtype='i'), col)
    assert check_segments(step, cuts, list(bands.segments(step, cuts))) == 2*n


def check_warp(u):
    """Model the register loads, shuffle sources and stores in points."""
    height = u if u <= 5 else (u+1)//2
    width = u if u <= 8 else 5
    registers = {}
    for lane in range(32):
        row, col = divmod(lane, width)
        if row >= height:
            continue
        for i, p in enumerate(range(row, u, height)):
            for j, q in enumerate(range(col, u, width)):
                registers[lane, i, j] = (p, q)
    assert len(registers) == len(set(registers.values())) == u*u
    for (lane, i, j), (p, q) in registers.items():
        row, col = divmod(lane, width)
        for k in range(u):
            assert registers[row*width+k%width, i, k//width] == (p, k)
            assert registers[(k%height)*width+col, k//height, j] == (k, q)


def check(t, m):
    p = dense.plan(np, stream, t, m)
    u = 4
    cp = Capture()
    a, b, c = [np.empty((1, p['q']*u, p['q']*u), dtype='f') for _ in range(3)]
    run, _, _ = bands.build(cp, p, u, a, b, c)
    run()
    cuts = bands.ranges(p)
    check_stripes(p, cuts, cp.calls, u*u)
    pieces = [args[2:5] for name, _, args in cp.calls if name == 'resume']
    ops = check_segments(p['layers'][2][0], cuts[4:], pieces)
    gates, adds = check_gates(p, cuts, cp.calls, u*u, m)
    charges = [sum(step.ops for step in bank)+extra
               for bank, extra in zip(p['layers'], adds, strict=True)]
    assert charges == p['maps']
    print(f"t={t} m={m} gates={gates} resume additions={ops} full map charges={charges}")


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    check(4, 3)
    check(6, 5)
    check_chunk()
    for u in (4, 5, 6, 7, 8, 10):
        check_warp(u)
    print('Chunk boundary and six warp layouts passed.')
