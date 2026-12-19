"""Exact certificates for LITA composition and sharing across tensor powers."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
from math import lcm
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

import lita_orbits as lita
from counts import lita_cost, lita_cover


def check_tensor(axes, n, executable):
    """Stream scaled sparse coefficient rows, preserving the exact rationals."""
    scale = lcm(*(int(d) for _, _, _, den in axes for d in np.unique(den)))
    rank = len(axes[0][0]) - 1
    with subprocess.Popen([executable], stdin=subprocess.PIPE) as process:
        with process.stdin as stream:
            stream.write(np.array([n, rank, scale], dtype=np.int64).tobytes())
            for ptr, idx, num, den in axes:
                if scale * max(abs(int(num.min())), abs(int(num.max()))) >= 2**63:
                    raise OverflowError("denominator clearing exceeds int64")
                values = num * (scale // den)
                pairs = np.column_stack((idx, values))
                if pairs.dtype != np.int64:
                    raise TypeError("expected signed 64-bit entries")
                sizes = np.diff(ptr).astype(np.int64)
                for i, count in enumerate(sizes):
                    stream.write(count.tobytes())
                    stream.write(pairs[ptr[i]:ptr[i+1]].tobytes())
            for axis in axes[:2]:
                first, _ = lita.projective_classes(axis)
                if len(first) != 13463 or first[-1] != 14179:
                    raise ValueError("unexpected projective representatives")
                stream.write(first[:-1].astype(np.int64).tobytes())
        if process.wait():
            raise ArithmeticError("incorrect LITA tensor")


def component_counts(axes):
    """Bipartite multigraph of the two input lines used by each LITA term."""
    left, right = (lita.projective_classes(axis)[1] for axis in axes[:2])
    graph = {}
    for i, j in zip(left, right, strict=True):
        a, b = int(i), -int(j)-1
        graph.setdefault(a, []).append(b)
        graph.setdefault(b, []).append(a)
    if any(len(set(edges)) != len(edges) for edges in graph.values()):
        raise ArithmeticError("unexpected multiple edge")
    counts = Counter()
    for start in list(graph):
        if start not in graph:
            continue
        queue = [start]
        left_count = right_count = degree_sum = 0
        while queue:
            v = queue.pop()
            if v not in graph:
                continue
            edges = graph.pop(v)
            left_count += int(v >= 0)
            right_count += int(v < 0)
            degree_sum += len(edges)
            queue.extend(edges)
        counts[left_count, right_count, degree_sum//2] += 1
    return counts


# The trace direction is common to four pairs. These are term indices in
# the pinned LITA archive, before deduplication, counted from zero.
SUPPORT = ([14171, 14172, 14174, 14175, 14176, 14177, 14178, 14179],
           [14170, 14171, 14173, 14174, 14176, 14177, 14178, 14179])


def check_trace_pairs(axes):
    for side, (axis, ids) in enumerate(zip(axes[:2], SUPPORT, strict=True)):
        ptr, idx, num, den = axis
        # Use Python integers. Clear all denominators and rescale the
        # last four left representatives by (2,-2,-2,2)/49.
        unit = 1058400*49
        x = np.zeros((8, 1024), dtype=object)
        for k, i in enumerate(ids):
            factor = unit if side or k < 4 else 1058400*(2, -2, -2, 2)[k-4]
            for p in range(ptr[i], ptr[i+1]):
                a, r = divmod(int(num[p])*factor, int(den[p]))
                if r:
                    raise ValueError("trace pair denominator")
                x[k, idx[p]] = a
        d = np.eye(32, dtype=object).ravel() * (unit if not side else -unit//14)
        if not (np.array_equal(x[0]-x[3], d) and np.array_equal(x[1]-x[2], d)
                and np.array_equal(x[6]-x[4], 2*d) and np.array_equal(x[7]-x[5], 2*d)
                and np.array_equal(15*(x[5]+x[7]), 60*(x[0]+x[3]) + 64*(x[1]+x[2])
                                   + 15*(x[4]+x[6]))):
            raise ArithmeticError("trace pair or midpoint mismatch")
    for axis in axes[:2]:
        _, labels = lita.projective_classes(axis)
        support = sorted(set(SUPPORT[0]) | set(SUPPORT[1]))
        if np.any(np.bincount(labels)[labels[support]] != 1):
            raise ValueError("trace pair edges must be isolated")
    print("Trace pairs verified on both sides, including midpoint and isolation checks.")


def gate_fixture(axes):
    """Execute the 98,303-product algorithm over a prime field."""
    p = lita.PRIME
    (u, left), (v, right) = [lita.projective_classes(axis) for axis in axes[:2]]
    du, dv = np.bincount(left), np.bincount(right)
    # Choose left only for stars with one left endpoint and two right endpoints.
    flipped = ((du[left] == 2) & (np.bincount(left, weights=dv[right])[left] == 2))
    selected = [np.unique(left[flipped]), np.unique(right[~flipped])]
    rng = np.random.default_rng(20261219)
    a, b = rng.integers(1, p, (2, 64, 64), dtype=np.int64)
    coeffs = [lita.modular_coefficients(axis) for axis in axes]
    x, y = [lita.block_forms(axis, coeff, matrix)
            for axis, coeff, matrix in zip(axes, coeffs, (a,b))]
    shared = np.zeros(lita.RANK, dtype=np.int64)
    gates = 0
    for side, (axis, forms, first, labels, use) in enumerate(
            [(axes[0], x, u, left, flipped), (axes[1], y, v, right, ~flipped)]):
        reps = first[selected[side]]
        if side == 1:
            if not set(SUPPORT[1]) <= set(reps):
                raise ValueError("trace interpolation support missing")
            reps = reps[reps != SUPPORT[1][-1]]
        q = np.zeros(lita.RANK, dtype=np.int64)
        q[reps] = forms[reps,1]*forms[reps,2] % p
        gates += len(reps)
        if side == 1:
            weights = [120, 128, -128, -120, -15, 15, 15]
            q[-1] = int(q[SUPPORT[1][:-1]] @ weights) * pow(15, -1, p) % p
        scale = coeffs[side][axis[0][:-1]]
        rep = first[labels[use]]
        ratio = scale[use] * [pow(int(c), -1, p) for c in scale[rep]] % p
        shared[use] = q[rep] * ratio**2 % p
    tr = [0,2,1,3]
    x[flipped], y[flipped] = y[flipped][:,tr], x[flipped][:,tr]
    out = np.empty_like(x)
    for i in (0,1):
        r, s = x[:,2*i], x[:,2*i+1]
        mixed = (r+y[:,2])*(s+y[:,1])-shared
        out[:,2*i] = (r*(y[:,0]-s-y[:,1])+mixed) % p
        out[:,2*i+1] = (s*(y[:,3]-r-y[:,2])+mixed) % p
        gates += 3*lita.RANK
    out[flipped] = out[flipped][:,tr]
    ptr, idx, _, _ = axes[2]
    terms = np.repeat(np.arange(lita.RANK), np.diff(ptr))
    blocks = np.zeros((1024,4), dtype=np.int64)
    for j in range(4):
        np.add.at(blocks[:,j], idx, coeffs[2]*out[terms,j])
    actual = blocks.reshape(32,32,2,2).transpose(0,2,1,3).reshape(64,64)
    if gates != 98303 or not np.array_equal(actual%p, (a@b)%p):
        raise ArithmeticError("64x64 gate count or product mismatch")
    print(f"64x64 dense product verified modulo {p}, {gates} gates.")


LEAVES = (2, 4, 8, 16, 32)


def main():
    with urlopen(lita.URL, timeout=30) as response:
        data = response.read()
    if sha256(data).hexdigest() != lita.DIGEST:
        raise ValueError("LITA32 hash mismatch")
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        axes = [lita.read_axis(archive, name) for name in "uvw"]
    with TemporaryDirectory() as temp:
        binary = Path(temp) / "verify_lita"
        source = Path(__file__).with_name("verify_lita.cpp")
        subprocess.run(["c++", "-std=c++17", "-O3", str(source), "-o", str(binary)], check=True)
        check_tensor(axes, 32, binary)
    counts = component_counts(axes)
    print("Components (left, right, edges)", counts, flush=True)
    if counts != {(1,1,1): 11790, (2,2,3): 478, (1,2,2): 239, (2,1,2): 239}:
        raise ArithmeticError("unexpected component decomposition")
    check_trace_pairs(axes)
    gate_fixture(axes)
    if [lita_cover(m) for m in range(3)] != [1, 13223, 174961971]:
        raise ArithmeticError("correction dimension mismatch")
    if lita_cost(1,4)**5 >= lita.RANK**7:
        raise ArithmeticError("power-law comparison failed")
    for m in range(3):
        print("depth", m, "cover", lita_cover(m), "sizes and multiplication counts",
              {k*32**m: lita_cost(m, k) for k in LEAVES})
    for k in LEAVES:
        # Compare integer fifth powers to avoid rounding at the crossing.
        j = k.bit_length() - 1
        first = next(m for m in range(32)
                     if lita_cost(m,k)**5 < lita.RANK**(5*m+j))
        print("leaf", k, "first depth below the power-law benchmark", first)


if __name__ == "__main__":
    main()
