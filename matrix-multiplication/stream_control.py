"""Offline, Torch-free LITA32 control tables for the Metal stream.

python3 -B stream_control.py --check --matched /tmp/ttwo-matched-20261219.npz
python3 -B stream_control.py --generator /tmp/t2rank_lita.py --offline --save tables.npz

The last triple is in forward test order. Apply Wt, St, Lt in that
order on the return path and transpose the final trace coordinates.
"""
import argparse
import ast
from contextlib import ExitStack
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import ModuleType
from zipfile import ZipFile

import numpy as np

import lita_orbits
import weighted_lita


SOURCE = Path("/tmp/t-two-lita-matched-source.npz")
GENERATOR = Path("/tmp/t2rank_lita.py")
NAMES = ("L", "S", "U", "V", "Lt", "St", "Wt")
WORDS = (32541, 15717, 144003, 144003, 32375, 15732, 130998)
# Concatenated little-endian words in NAMES order from matched_tables.save.
PACKED = "13f8738a76978452a55dc5a88fc9e7e7204a971e36a7fe085c0cd4bf91ac91db"


def _function(filename, name):
    """Reuse the two pure functions without importing their GPU front ends."""
    path = Path(__file__).with_name(filename)
    tree = ast.parse(path.read_text(), filename=str(path))
    fn, = (f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == name)
    namespace = {"np": np, "lru_cache": lru_cache}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def _generator(path):
    source = Path(path).read_bytes()
    if sha256(source).hexdigest() != weighted_lita.DIGEST:
        raise ValueError("pinned LITA generator hash mismatch")
    gen = ModuleType("pinned_lita")
    exec(compile(source, str(path), "exec"), vars(gen))
    return gen


def _check_archive(data, gen):
    """Compare all 8,607,816 reduced rational entries without loading an axis."""
    with ExitStack() as stack:
        archive = stack.enter_context(ZipFile(BytesIO(data)))

        def member(name, dtype, length):
            f = stack.enter_context(archive.open(name + ".npy"))
            fmt = np.lib.format
            if (fmt.read_magic(f) != (1, 0) or
                    fmt.read_array_header_1_0(f) != ((length,), False, np.dtype(dtype))):
                raise ValueError(f"wrong NPY header for {name}")
            return f

        streams = []
        for name in "uvw":
            ptr = member(name + "_indptr", "<i8", 14181)
            if ptr.read(8) != bytes(8):
                raise ArithmeticError("nonzero initial pointer")
            streams.append((ptr, member(name + "_indices", "<i4", 2869272),
                            member(name + "_numerators", "<i8", 2869272),
                            member(name + "_denominators", "<i8", 2869272)))
        lift = gen._Lift(32)
        offsets = [0, 0, 0]
        rank = 0
        for section in (gen._triangles, gen._ordinary_edges, gen._boundary_edges, gen._center):
            for triple in section(lift):
                for col, (f, stream) in enumerate(zip(triple, streams, strict=True)):
                    # In the archive W scatters to AB, while the factor tests tr(ABC).
                    row = gen.SparseAxis._encode(f.numerators, f.denominator,
                                                 32 if col == 2 else 0)
                    offsets[col] += len(row[0])
                    if (stream[0].read(8) != offsets[col].to_bytes(8, "little") or
                            any(s.read(len(a)*a.itemsize) != a.tobytes()
                                for s, a in zip(stream[1:], row, strict=True))):
                        raise ArithmeticError(f"archive mismatch at {'uvw'[col]} term {rank}")
                rank += 1
        if rank != 14180 or any(s.read(1) for axis in streams for s in axis):
            raise ArithmeticError("incomplete archive comparison")


def _checked(tables):
    digest = sha256()
    for key, size in zip(NAMES, WORDS, strict=True):
        a = tables[key]
        if a.dtype != np.dtype("<u4") or a.shape != (size,):
            raise ValueError(f"wrong packed layout for {key}")
        digest.update(a)
    if digest.hexdigest() != PACKED:
        raise ArithmeticError("packed tables differ from the matched control")
    return ((tables["L"], tables["S"], tables["U"]),
            (tables["L"], tables["S"], tables["V"]),
            (tables["Lt"], tables["St"], tables["Wt"]))


def _build(gen):
    # _factor verifies every composed row against the generator over Q.
    factor = _function("lita_factored.py", "_factor")
    csr = _function("matched_tables.py", "_csr")
    lift, adjust, u, v, w = factor(gen, 32)
    return _checked(dict(L=csr(lift), S=csr(adjust), U=csr(u), V=csr(v),
                         Lt=csr(lift, 1024), St=csr(adjust, len(lift)),
                         Wt=csr(w, len(adjust))))


def generate(generator=GENERATOR):
    """Regenerate from the pinned script alone, checking the packed result."""
    return _build(_generator(generator))


def load(path=SOURCE, generator=GENERATOR):
    """Verify the pinned expanded NPZ and return the three factored axes."""
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != lita_orbits.DIGEST:
        raise ValueError("pinned LITA32 archive hash mismatch")
    gen = _generator(generator)
    _check_archive(data, gen)
    return _build(gen)


def load_packed(path):
    """Fast path for a previously checked --save or matched_tables archive."""
    with np.load(path, allow_pickle=False) as f:
        return _checked({key: f[key] for key in NAMES})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=SOURCE)
    parser.add_argument("--generator", type=Path, default=GENERATOR)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="check the expanded archive (default)")
    mode.add_argument("--offline", action="store_true", help="use the pinned script alone")
    parser.add_argument("--matched", type=Path, help="compare with an existing matched NPZ")
    parser.add_argument("--save", type=Path, help="write just the seven packed arrays")
    args = parser.parse_args()
    axes = generate(args.generator) if args.offline else load(args.source, args.generator)
    left, right, test = axes
    arrays = dict(zip(NAMES, (*left, right[2], *test), strict=True))
    if args.matched:
        with np.load(args.matched, allow_pickle=False) as old:
            for name, a in arrays.items():
                ref = old[name]
                if ref.dtype != a.dtype or not np.array_equal(a, ref):
                    raise ArithmeticError(f"matched table differs at {name}")
    if args.save:
        np.savez(args.save, **arrays)
    print("LITA32", "generator only" if args.offline else "archive and generator",
          "14180 terms, packed SHA-256", PACKED)
    if args.matched:
        print("All seven matched arrays identical")


if __name__ == "__main__":
    main()
