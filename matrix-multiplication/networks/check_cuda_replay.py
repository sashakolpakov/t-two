"""Audit the independent D2 inputs against the original CUDA schedules without a GPU."""
import argparse
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from statistics import median

DIRECTORY = Path(__file__).resolve().parent / "cuda-replay"
ORDERS = (10240, 20480, 40960)
SEED = 20261227


def replay_inputs(directory):
    """Optional byte check on the x86-64 NumPy build used by the measurements."""
    import numpy as np

    for n in ORDERS:
        row = json.loads((directory / f"n{n}-{SEED}.json").read_text())["raw"]
        rng = np.random.default_rng(SEED)
        for key in ("a", "b"):
            digest = sha256()
            for _ in range(0, n, 128):
                digest.update(rng.standard_normal((128, n), dtype="f4"))
            if digest.hexdigest() != row["inputs"][key]:
                raise ValueError(f"Input {key} differs at {n}. Check NumPy version and architecture.")
        order = list(permutations(("d2", "hs2", "cublas")))
        rng.shuffle(order)
        if order != list(map(tuple, row["order"])):
            raise ValueError(f"Shuffled method orders differ at {n}")
        print(f"Regenerated both input digests and all six method orders at {n}", flush=True)


def check():
    from live_cuda import METHODS, comparisons, export_checkout, receipt_paths, verify_sources

    files = export_checkout()
    pinned = verify_sources(files)
    archived = [json.loads(files[path]) for _, path in receipt_paths()]
    seen = {digest for row in archived for digest in row["inputs"].values()}
    for n in ORDERS:
        path = DIRECTORY / f"n{n}-{SEED}.json"
        receipt = json.loads(path.read_text())
        row = receipt["raw"]
        if (row["device"], row["driver"], row["cupy"], row["numpy"]) != (
            "NVIDIA RTX A6000", 13000, "14.3.0", "2.4.4"
        ) or row["tf32"] is not False:
            raise ValueError(f"{path.name} has unexpected hardware or library settings")
        inputs = row["inputs"]
        if set(inputs) != {"a", "b"}:
            raise ValueError(f"{path.name} is missing input hashes")
        for digest in inputs.values():
            if len(bytes.fromhex(digest)) != 32 or digest in seen:
                raise ValueError(f"{path.name} has a malformed or reused input hash")
            seen.add(digest)
        summary = comparisons(row, n, SEED, pinned[n])
        if summary != receipt["summary"]:
            raise ValueError(f"Recorded summary disagrees with raw times in {path.name}")
        print(n, "relative errors", *(f"{m}={row['relative_frobenius'][m]:.4g}" for m in METHODS))
        for clock, key in (("gpu", "samples_ms"), ("wall", "wall_ms")):
            times = row[key]
            print(clock, "median ms", *(f"{m}={median(times[m]):.2f}" for m in METHODS))
            for m in METHODS[1:]:
                paired = [a - b for a, b in zip(times[m], times["d2"])]
                result = summary[clock][f"d2_vs_{m}"]
                print(f"  vs {m}: {result['wins']}/6 wins, "
                      f"{result['median_paired_saving_pct']:+.2f}% paired savings, "
                      f"{median(paired):+.3f} ms median, {min(paired):+.3f} ms minimum")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-only", type=Path, metavar="DIR",
                        help="replay the original NumPy generator against receipts in DIR")
    args = parser.parse_args()
    if args.inputs_only is None:
        check()
    else:
        replay_inputs(args.inputs_only)
