"""Build matched LITA32 coefficient tables and projective line metadata.

CSR pointers are absolute offsets in uint32 words. Each entry holds its
column index followed by the float32 bits of a high and a low coefficient.
Rows retain the pinned generator's order and scales. Wt acts in trace
coordinates, so transpose the final 32 by 32 output after applying Lt.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from urllib.request import urlopen

import numpy as np

import lita_factored
import lita_orbits as lita


def _csr(rows, transpose_dim=None):
    # Python integer division rounds the rational directly to binary64.
    data = [[(j, v / row.denominator) for j, v in row.numerators.items()]
            for row in rows]
    if transpose_dim is not None:
        cols = [[] for _ in range(transpose_dim)]
        for i, row in enumerate(data):
            for j, value in row:
                cols[j].append((i, value))
        data = cols

    ptr = np.cumsum([len(data) + 1] + [3 * len(row) for row in data])
    if ptr[-1] > np.iinfo(np.uint32).max:
        raise OverflowError("CSR exceeds the Metal word address range")
    packed = np.empty(ptr[-1], dtype=np.uint32)
    packed[:len(ptr)] = ptr
    entries = packed[len(ptr):].reshape(-1, 3)
    pairs = np.asarray([pair for row in data for pair in row], dtype=np.float64)
    entries[:, 0] = pairs[:, 0]
    weights = pairs[:, 1]
    high = weights.astype(np.float32)
    low = (weights - high.astype(np.float64)).astype(np.float32)
    entries[:, 1] = high.view(np.uint32)
    entries[:, 2] = low.view(np.uint32)
    return packed


def _check_axis(gen, lift, adjust, short, axis, name):
    """Compare every expanded rational coefficient, including its term index."""
    ptr, idx, num, den = axis
    if name == "w":
        # The archive writes AB directly. The generator pairs it with C in tr(ABC).
        idx = (idx % 32) * 32 + idx // 32

    def expand(row, basis):
        return gen._Form.sum(basis[j] * v for j, v in row.numerators.items()) / row.denominator

    for term, (row, start, stop) in enumerate(zip(short, ptr[:-1], ptr[1:], strict=True)):
        full = expand(expand(row, adjust), lift)
        # read_axis has already checked that the stored support has unique
        # indices and nonzero values. Compare with unbounded integer products.
        if len(full.numerators) != stop - start or any(
                full.numerators.get(int(idx[p]), 0) * int(den[p]) !=
                int(num[p]) * full.denominator for p in range(start, stop)):
            raise ArithmeticError(f"LITA32 {name} term {term} differs from the archive")


def _metadata(inputs):
    """Number components by first term. All indices are zero-based."""
    sides = np.full((lita.RANK, 7), -1, dtype=np.int32)
    ratios = np.empty((lita.RANK, 2), dtype=np.float64)
    incident = [defaultdict(list), defaultdict(list)]
    for col, axis in enumerate(inputs):
        ptr, _, num, den = axis
        first, labels = lita.projective_classes(axis)
        representative = first[labels]
        sides[:, 3 + col] = representative
        sides[:, 5 + col] = np.bincount(labels)[labels]
        for term, ref in enumerate(representative):
            incident[col][ref].append(term)
            p, q = ptr[term], ptr[ref]
            # actual form = ratio * first form, including the sign. A pure
            # product of two entries from this form uses the squared ratio.
            a = int(num[p]) * int(den[q])
            b = int(den[p]) * int(num[q])
            if not b or abs(a) != abs(b):
                raise ArithmeticError("expected an exact signed-unit ratio")
            ratios[term, col] = a // b

    if len(np.unique(sides[:, 3:5], axis=0)) != lita.RANK:
        raise ArithmeticError("duplicate input line pair")
    counts = Counter()
    component = 0
    for start in range(lita.RANK):
        if sides[start, 0] != -1:
            continue
        terms = []
        pending = [start]
        while pending:
            term = pending.pop()
            if sides[term, 0] != -1:
                continue
            sides[term, 0] = component
            terms.append(term)
            for col in (0, 1):
                pending.extend(incident[col][sides[term, 3 + col]])
        left = len(set(sides[terms, 3]))
        right = len(set(sides[terms, 4]))
        sides[terms, 1:3] = left, right
        counts[left, right, len(terms)] += 1
        component += 1
    if counts != {(1, 1, 1): 11790, (1, 2, 2): 239, (2, 1, 2): 239, (2, 2, 3): 478}:
        raise ArithmeticError(f"unexpected LITA32 incidence graph: {counts}")
    return sides, ratios


def build():
    """Return seven CSR maps, per-term component data and the U,V scale ratios.

    The seven int32 columns are component ID, left and right vertex counts,
    first term on each input line (U then V), and the two line degrees.
    """
    gen = lita_factored._generator(None)
    lift, adjust, u, v, w = lita_factored._factor(gen, 32)
    with urlopen(lita.URL, timeout=30) as response:
        data = response.read()
    if sha256(data).hexdigest() != lita.DIGEST:
        raise ValueError("pinned LITA32 archive hash mismatch")
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        inputs = []
        for name, rows in zip("uvw", (u, v, w)):
            axis = lita.read_axis(archive, name)
            _check_axis(gen, lift, adjust, rows, axis, name)
            if name != "w":
                inputs.append(axis)
    sides, ratios = _metadata(inputs)
    norms = [np.sqrt(np.add.reduceat((num/den)**2, ptr[:-1]))
             for ptr, _, num, den in inputs]
    # Reciprocal powers of two preserve the bilinear output. Cache the
    # pure products before scaling, so the trace identities stay valid.
    balance = 2.0**np.rint(0.5*np.log2(norms[1]/norms[0]))
    tables = dict(L=_csr(lift), S=_csr(adjust), U=_csr(u), V=_csr(v),
                  balance=balance.astype(np.float32),
                  Wt=_csr(w, len(adjust)), St=_csr(adjust, len(lift)),
                  Lt=_csr(lift, lita.DIM))
    return tables, sides, ratios


def save(path):
    """Write one reproducible NumPy archive without object arrays."""
    tables, sides, ratios = build()
    np.savez(path, **tables, sides=sides, ratios=ratios)
