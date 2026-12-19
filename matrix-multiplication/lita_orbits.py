"""Check right-factor sharing for 64x64 multiplication using LITA32 and 2x2 leaves.

Requires NumPy. Reads the compressed pinned archive in memory. The outer
scheme's tensor identity is assumed from the source. This program verifies
the sharing over Q, tests two complete 64x64 products modulo 65521, and
certifies independence of the distinct right squares on rows of width <=12.
Each leaf uses six term-specific products and one shareable pure-right
product. Equal normalized right forms give one common product, with the
square of the original scale restored in each leaf. The higher-width forms
participate in the duplicate check but are outside the independence claim.

The pinned archive has 12,746 singleton lines and 717 doubletons. This
gives 6*14,180 + 13,463 = 98,543 products, saving 717 against independent
seven-product leaves. Each of the 10,637 distinct lines of width <=12 has
a private square coordinate at its elimination step, forcing its coefficient
in any relation on these rows to vanish. Thus no two-orbit relation occurs
wholly in this subset. The other 2,826 lines are outside this search.

The upstream verifier described in the pinned README runs random floating
point and finite-field tests. Our fixtures evaluate all 4,096 outputs of the
shared circuit exactly at the two chosen input pairs in the finite field.
The bounded independence checker uses a 1,024^2 counter array and enumerates
at most 78 upper-triangular entries per included row. It forms no square
matrix of dimension 14,180 and no dense coefficient tensor of dimension 1,024^3.
"""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from urllib.request import urlopen

import numpy as np


URL = ("https://raw.githubusercontent.com/khoruzhii/lita/"
       "1486ce42b393f689f509ecd79717f8bc98a9d57b/schemes/32x32x32_r14180.npz")
DIGEST = "3aac206cbf2201d4c534717fdea16bbf63c26855f42ae97fd6ed1d1398d9f80d"
RANK, DIM, PRIME = 14180, 1024, 65521


def read_axis(archive, name):
    ptr, idx, num, den = (archive[f"{name}_{part}"] for part in
                          ("indptr", "indices", "numerators", "denominators"))
    if (any(a.dtype.kind != "i" or a.ndim != 1 for a in (ptr, idx, num, den))
            or len(ptr) != RANK + 1 or ptr[0] != 0 or not np.all(np.diff(ptr) > 0)
            or ptr[-1] != len(idx) or len(idx) != len(num) or len(idx) != len(den)
            or idx.min() < 0 or idx.max() >= DIM or np.any(num == 0) or den.min() <= 0):
        raise ValueError(f"malformed rational CSR axis {name}")
    diffs = np.diff(idx)
    diffs[ptr[1:-1] - 1] = 1
    if diffs.min() <= 0:
        raise ValueError(f"unsorted or repeated entry in {name}")
    return ptr, idx, num, den


def projective_classes(axis):
    ptr, idx, num, den = axis
    # Bound every int64 cross-product used to normalize a rational row.
    max_num = max(abs(int(num.min())), abs(int(num.max())))
    if max_num * int(den.max()) > np.iinfo(np.int64).max:
        raise OverflowError("projective cross-product too large")
    classes = {}
    first = []
    labels = []
    for i, (start, stop) in enumerate(zip(ptr, ptr[1:])):
        a, b = num[start:stop], den[start:stop]
        top, bottom = a * b[0] * np.sign(a[0]), b * abs(a[0])
        divisor = np.gcd(top, bottom)
        key = (idx[start:stop].tobytes(), (top // divisor).tobytes(),
               (bottom // divisor).tobytes())
        label = classes.setdefault(key, len(classes))
        if label == len(first):
            first.append(i)
        labels.append(label)
    return np.array(first), np.array(labels)


def check_small_squares(axis, first, width=12):
    """Eliminate via private nonzero entries of vv^T. All counts are exact."""
    ptr, idx, _, _ = axis
    active = first[np.diff(ptr)[first] <= width].tolist()
    total = len(active)

    @lru_cache(maxsize=None)
    def triangle(length):
        return np.triu_indices(length)

    def columns(i):
        coords = idx[ptr[i]:ptr[i + 1]]
        j, k = triangle(len(coords))
        return DIM * coords[j] + coords[k]

    counts = np.zeros(DIM * DIM, dtype=np.int32)
    for i in active:
        counts[columns(i)] += 1
    used = np.count_nonzero(counts)
    while active:
        pending = []
        for i in active:
            cols = columns(i)
            if np.any(counts[cols] == 1):
                counts[cols] -= 1
            else:
                pending.append(i)
        if len(pending) == len(active):
            raise ValueError("private coordinates did not certify the remaining squares")
        active = pending
    return total, used


def modular_coefficients(axis):
    _, _, num, den = axis
    denominators = np.unique(den)
    inverses = np.zeros(den.max() + 1, dtype=np.int64)
    inverses[denominators] = [pow(int(d), -1, PRIME) for d in denominators]
    return ((num % PRIME) * inverses[den]) % PRIME


def block_forms(axis, values, matrix):
    ptr, idx, _, _ = axis
    blocks = matrix.reshape(32, 2, 32, 2).transpose(0, 2, 1, 3).reshape(DIM, 4)
    return np.stack([np.add.reduceat(values * blocks[idx, p], ptr[:-1]) % PRIME
                     for p in range(4)], axis=1)


def leaf_products(a, b, scales, first, labels):
    # Evaluate the pure product once per projective class, in normalized coordinates.
    inv = np.array([pow(int(s), -1, PRIME) for s in scales[first]])
    off01 = b[first, 1] * inv % PRIME
    off10 = b[first, 2] * inv % PRIME
    shared = (off01 * off10 % PRIME)[labels] * (scales * scales % PRIME) % PRIME
    out = np.empty_like(a)
    for i in range(2):
        x, y = a[:, 2*i], a[:, 2*i+1]
        mixed = (x + b[:, 2]) * (y + b[:, 1])
        out[:, 2*i] = (x * (b[:, 0] - y - b[:, 1]) + mixed - shared) % PRIME
        out[:, 2*i+1] = (y * (b[:, 3] - x - b[:, 2]) + mixed - shared) % PRIME
    return out


def dense_fixtures(archive, v, first, labels):
    rng = np.random.default_rng(20261219)
    inputs = [rng.integers(1, PRIME, (2, 64, 64), dtype=np.int64) for _ in range(2)]
    u = read_axis(archive, "u")
    u_values = modular_coefficients(u)
    left = [block_forms(u, u_values, a) for a, _ in inputs]
    del u, u_values
    v_values = modular_coefficients(v)
    scales = v_values[v[0][:-1]]
    leaves = [leaf_products(x, block_forms(v, v_values, b), scales, first, labels)
              for x, (_, b) in zip(left, inputs)]
    del v_values
    w = read_axis(archive, "w")
    w_values = modular_coefficients(w)
    which = np.repeat(np.arange(RANK, dtype=np.int32), np.diff(w[0]))
    # Each coordinate has at most RANK summands of magnitude < PRIME^2.
    for leaf, (a, b) in zip(leaves, inputs):
        blocks = np.zeros((DIM, 4), dtype=np.int64)
        for p in range(4):
            np.add.at(blocks[:, p], w[1], w_values * leaf[which, p])
        actual = blocks.reshape(32, 32, 2, 2).transpose(0, 2, 1, 3).reshape(64, 64)
        if not np.array_equal(actual % PRIME, (a @ b) % PRIME):
            raise ValueError("shared 64x64 circuit disagrees with direct multiplication")


def main():
    with urlopen(URL, timeout=30) as response:
        data = response.read()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("pinned LITA archive hash mismatch")
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        meta = json.loads(archive["metadata_json"].item())
        if (meta["coefficient_field"], meta["rank"], meta["tensor"]) != ("Q", RANK, [32]*3):
            raise ValueError("unexpected LITA scheme")
        v = read_axis(archive, "v")
        first, labels = projective_classes(v)
        histogram = Counter(np.bincount(labels).tolist())
        small, cols = check_small_squares(v, first)
        dense_fixtures(archive, v, first, labels)
    print(f"{len(first)} distinct right lines. Multiplicity histogram {dict(sorted(histogram.items()))}.")
    print(f"{small} distinct width <=12 squares independent, using {cols} coefficient pairs.")
    print(f"64x64 scalar products: {6*RANK + len(first)}. Two full dense fixtures passed mod {PRIME}.")


if __name__ == "__main__":
    main()
