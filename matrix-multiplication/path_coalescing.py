"""Signed path coalescing for the narrow free-origin matrix products.

Run python3 -B -S path_coalescing.py for an exact CPU check. The order-16
schedule is the seven-shift layout of fragment_cut. Orders 18 and 20 use
the cyclic batches of wide_metal. No Metal or NumPy imports are needed.

For plan = compact(d, j), p always denotes a zero-based position in batch j.
Its global product ID is batches(d)[j][p]. For each slot s in plan, store
one form at each compact index r, using original row p = s.reps[r] times
s.signs[p]. Then original row i equals s.signs[i] times stored row
s.index[i]. The default representatives have positive signs. Optionally
use plan.unsigned_products() to orient singleton rows before emission.

In the trace sum, transfer all three row signs onto the product. For each
output r, store the sum over i in plan.z.members[r] of

    plan.product_signs[i] * X[plan.x.index[i]] @ Y[plan.y.index[i]].

Apply the transpose of plan.z.restrict(test_suffix) to these sums. This
works for arbitrary matrix blocks, preserving multiplication order. The
proof concerns real arithmetic. Sign movement can affect signed zero, and
concatenating inner loops can also change ordinary floating-point rounding.
"""
from collections import Counter
from copy import copy
from fractions import Fraction
from functools import cache
from math import comb
from random import Random
from typing import NamedTuple

from affine_planes import extract
import larger_groups
import plane_incidence
from shear_potential import axis


@cache
def batches(d):
    if d == 8:
        groups = plane_incidence.batches()
    elif d in (9, 10):
        groups = [list(larger_groups.positions(d, g)) for g in larger_groups.interior(d)]
        start = 16*comb(d+1, 3) + 12*d*(d-1)
        mid = start + 26*((d+1)//2)
        groups.extend((range(start, mid), range(mid, start+26*d+10)))
    else:
        raise ValueError("expected 8, 9 or 10 ordinary labels")
    return tuple(map(tuple, groups))


@cache
def _axes(d):
    return tuple(axis(2*d, s, pin=False, narrow=True) for s in range(3))


class Slot(NamedTuple):
    index: tuple
    reps: tuple
    signs: tuple

    @property
    def members(self):
        rows = [[] for _ in self.reps]
        for p, r in enumerate(self.index):
            rows[r].append(p)
        return tuple(map(tuple, rows))

    def restrict(self, tape):
        """Select signed representatives on a shallow copy of a batch tape."""
        if len(tape.outputs) != len(self.index):
            raise ValueError("wrong suffix length")
        sub = copy(tape)
        sub.outputs = [self.signs[p]*tape.outputs[p] for p in self.reps]
        if any(tape.outputs[p] != self.signs[p]*sub.outputs[r]
               for p, r in enumerate(self.index)):
            raise ValueError("incompatible signed row assignment")
        return sub


class Plan(NamedTuple):
    x: Slot
    y: Slot
    z: Slot

    @property
    def product_signs(self):
        return tuple(a*b*c for a, b, c in zip(*(s.signs for s in self), strict=True))

    def unsigned_products(self):
        """Absorb each minus in a singleton, preferring the test slot."""
        signs = [list(s.signs) for s in self]
        use = [Counter(s.index) for s in self]
        for p, sign in enumerate(self.product_signs):
            if sign < 0:
                # A path vertex has at most two neighbours. In particular
                # a paired output always has a singleton input available.
                for s in (2, 0, 1):
                    if use[s][self[s].index[p]] == 1:
                        signs[s][p] *= -1
                        break
                else:
                    raise ArithmeticError("missing singleton")
        return Plan(*(s._replace(signs=tuple(v)) for s, v in zip(self, signs)))

    def collapse(self, products):
        """Fold products of the compact operands supplied in original row order."""
        signed = [v if s > 0 else -v for v, s in zip(products, self.product_signs, strict=True)]
        return [signed[g[0]] if len(g) == 1 else signed[g[0]]+signed[g[1]]
                for g in self.z.members]


def _slot(rows):
    seen, reps, index, signs = {}, [], [], []
    for p, w in enumerate(rows):
        if not w:
            raise ArithmeticError("zero output wire")
        if abs(w) not in seen:
            seen[abs(w)] = len(reps)
            reps.append(p)
        r = seen[abs(w)]
        index.append(r)
        signs.append(1 if rows[reps[r]] == w else -1)
    if max(Counter(index).values()) > 2:
        raise ArithmeticError("expected singleton or pair")
    return Slot(tuple(index), tuple(reps), tuple(signs))


@cache
def compact(d, batch_index):
    """Return X, Y and test slot maps in stable first-occurrence order."""
    groups = batches(d)
    if not 0 <= batch_index < len(groups):
        raise IndexError("invalid batch")
    ids = groups[batch_index]
    return Plan(*(_slot([t.outputs[i] for i in ids]) for t in _axes(d)))


def _paths(d):
    """Predict signed pairs directly from the four-term path and its rotations."""
    first = 16*comb(d+1, 3)
    pairs = [{}, {}, {}]
    for start in range(first, first+12*d*(d-1), 12):
        for k in range(3):
            other = (k+1) % 3
            ids = [start+i for i in (k, 3+k, 9+other, 6+other)]
            for edge, sign in enumerate((-1, 1, -1)):
                key = tuple(sorted(ids[edge:edge+2]))
                pairs[(edge-k) % 3][key] = sign
    return pairs


def _check_forms(tape, expected):
    # The two deterministic evaluations are a separating certificate.
    # Proportional linear forms must have identical ratios. We require
    # distinct exact ratios for every distinct absolute wire. Equalities
    # and signs are proved directly by the wire IDs, never by sampling.
    rng = Random(1729)
    a, b = (tape.apply([rng.randrange(-2**28, 2**28) for _ in range(tape.n)])
            for _ in range(2))
    owners, rows = {}, {}
    for p, w in enumerate(tape.outputs):
        ratio = Fraction(a[p], b[p])
        assert owners.setdefault(ratio, abs(w)) == abs(w)
        rows.setdefault(abs(w), []).append(p)
    assert all(len(group) <= 2 for group in rows.values())
    observed = {}
    for g in rows.values():
        if len(g) == 2:
            i, j = g
            observed[i, j] = 1 if tape.outputs[i] == tape.outputs[j] else -1
    assert observed == expected


def _split(tape, groups):
    stop = tape.n + sum(sum(tape.totals[key]) for key in
                        ("ordinary inputs", "border", "margins"))
    specs = [extract(tape, stop, [tape.outputs[p] for p in ids]) for ids in groups]
    wires = sorted({w for keys, _ in specs for w in keys})
    inputs, front = extract(tape, tape.n, wires)
    assert inputs == list(range(1, tape.n+1))
    pos = {w: i for i, w in enumerate(wires)}
    return front, [([pos[w] for w in keys], sub) for keys, sub in specs]


def _check_adjoint(d, groups, layers):
    # Also test the actual restricted suffix evaluators and the global
    # row-major test transpose with nonsymmetric exact scalar inputs.
    n = 2*d
    a = [(7*i+3*j) % 11-5 for i in range(n) for j in range(n)]
    b = [(2*i-5*j) % 13-6 for i in range(n) for j in range(n)]
    u, v = (layers[s][0].apply(raw) for s, raw in enumerate((a, b)))
    accum = [0]*len(layers[2][0].outputs)
    observed = [{}, {}, {}]
    for j, ids in enumerate(groups):
        plan = compact(d, j)
        for s, slot in enumerate(plan):
            for group in slot.members:
                if len(group) == 2:
                    p, q = group
                    key = tuple(sorted((ids[p], ids[q])))
                    observed[s][key] = slot.signs[p]*slot.signs[q]
                    assert all(other.index[p] != other.index[q]
                               for r, other in enumerate(plan) if r != s)
        (ix, x), (iy, y), (iz, z) = (specs[j] for _, specs in layers)
        left, right = [u[i] for i in ix], [v[i] for i in iy]
        original = z.transpose([a0*b0 for a0, b0 in zip(x.apply(left), y.apply(right), strict=True)])
        oriented = plan.unsigned_products()
        assert oriented.product_signs == (1,)*len(ids)
        for variant in (plan, oriented):
            sx, sy, sz = (slot.restrict(t) for slot, t in zip(variant, (x, y, z)))
            # Compare the signed destination wire of every independent
            # product at the initial push of Tape.transpose. The remaining
            # reverse gates agree identically, even for arbitrary blocks.
            signs = variant.product_signs
            for r, members in enumerate(variant.z.members):
                for p in members:
                    before = z.outputs[p]*variant.x.signs[p]*variant.y.signs[p]
                    assert before == sz.outputs[r]*signs[p]
            X, Y = sx.apply(left), sy.apply(right)
            products = [X[r]*Y[c] for r, c in zip(variant.x.index, variant.y.index)]
            got = sz.transpose(variant.collapse(products))
            assert got == original
        for w, val in zip(iz, got, strict=True):
            accum[w] += val
    assert observed == _paths(d)
    result = layers[2][0].transpose(accum)
    assert result == [sum(a[i*n+h]*b[h*n+j] for h in range(n))
                      for j in range(n) for i in range(n)]


def verify(d, k=512):
    """Check all pairings and return exact counts for the 32x32 register tile."""
    if not __debug__:
        raise RuntimeError("enable assertions")
    if k < 32 or k % 32:
        raise ValueError("expected a positive multiple of 32")
    groups = batches(d)
    rank = {8: 2234, 9: 3028, 10: 3990}[d]
    assert sorted(i for ids in groups for i in ids) == list(range(rank))
    paths = _paths(d)
    pairs = 3*d*(d-1)
    for tape, expected in zip(_axes(d), paths):
        assert len(expected) == pairs
        _check_forms(tape, expected)
    # No two products on a paired output have proportional X or Y.
    assert not (paths[2].keys() & (paths[0].keys() | paths[1].keys()))
    layers = [_split(t, groups) for t in _axes(d)]
    _check_adjoint(d, groups, layers)
    live = 4*d*d+8*d+7
    assert all(len(front.outputs) == live for front, _ in layers)
    forward = [len(front.gates)+sum(len(sub.gates) for _, sub in specs)
               for front, specs in layers]
    widths = [sum(len(keys) for keys, _ in specs) for _, specs in layers]
    gates = sum(forward)+rank-4*d*d
    words = 3*(4*d*d+live+rank)+sum(widths)+widths[2]-live
    assert (gates, words) == {8: (16457, 13044), 9: (22187, 17830),
                              10: (29111, 23000)}[d]
    sizes = [[len(slot.reps) for slot in compact(d, j)] for j in range(len(groups))]
    assert all(sum(column) == rank-pairs for column in zip(*sizes))
    # One full k-by-k block per counted array access. The map kernels
    # lose two input writes and one test read per path. The leaf loses
    # one output write. Its explicit X,Y reads are repeated k/32 times
    # each, unchanged by address sharing. Exclude metadata and cache effects.
    area, h = k*k, k//2
    leaf_reads = 2*rank*(k//32)
    blocks = words + leaf_reads + rank
    # The transpose loses one add per pair. Independent reconstruction
    # moves that add into the leaf. With a concatenated contraction the
    # same seven accumulators also need just one 8-add reconstruction.
    products = 7*rank*h**3
    inner = rank*h*h*(10*(k//32)+8)
    total = 2*products+inner+gates*area
    return dict(d=d, k=k, rank=rank, pairs_per_slot=pairs, paired_output_shared_inputs=0,
                unique_per_slot=rank-pairs, peak_before=max(map(len, groups)),
                peak_after=tuple(map(max, zip(*sizes))),
                map_blocks=(words, words-3*pairs), leaf_read_blocks=leaf_reads,
                leaf_write_blocks=(rank, rank-pairs), explicit_blocks=(blocks, blocks-4*pairs),
                saved_bytes=4*pairs*area*4, products=products,
                map_ops=(gates*area, (gates-pairs)*area), merge_adds=pairs*area,
                total_original=total, total_separate=total,
                total_concatenated=total-pairs*(area+8*h*h))


if __name__ == "__main__":
    for d in (8, 9, 10):
        print(verify(d))
