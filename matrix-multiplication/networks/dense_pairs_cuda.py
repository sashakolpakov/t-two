"""Time the two recovered dense formulas separately against one-level Strassen."""
import argparse
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

import structured_cuda as cuda
import structured_metal as sm
from masked_pairs_cuda import orders

HERE = Path(__file__).resolve().parent
CANDIDATES = ("tetrahedron", "bilr")
CONTROL = "dense_strassen"
K = 1024
SEEDS = (29511, 29513)


def sources():
    return cuda.sources() | {name: sm.digest((HERE / name).read_bytes())
                             for name in ("dense_pairs_cuda.py", "masked_pairs_cuda.py")}


def time_pair(methods, a, b, out, seed):
    """One fully checked warm-up each, eight paired rounds, then full replay."""
    import timing
    from timing import cp
    assert len(methods) == 2
    ref = timing.reference(a, b)
    norm = float(cp.linalg.norm(ref))

    def validate(run):
        out.fill(cp.nan)
        run()
        error = timing.check(out, ref, norm)
        if not 0 <= error["relative"] < sm.TOLERANCE:
            raise ArithmeticError(error)
        return error

    errors = {m: validate(f) for m, f in methods.items()}
    cp.cuda.Stream.null.synchronize()
    order = orders(methods, seed)
    gpu, wall = ({m: [] for m in methods} for _ in range(2))
    start, end = cp.cuda.Event(), cp.cuda.Event()
    for row in order:
        for name in row:
            begin = perf_counter()
            start.record()
            methods[name]()
            end.record()
            end.synchronize()
            wall[name].append((perf_counter() - begin) * 1000)
            gpu[name].append(cp.cuda.get_elapsed_time(start, end))
    replay = {m: validate(f) for m, f in methods.items()}
    if replay != errors:
        raise ArithmeticError("Nonreproducible errors on replay")
    return dict(seed=seed, norm=norm, errors=errors, replay=replay, order=order, warmups=1,
                gpu_ms=gpu, wall_ms=wall, pool_bytes=cp.get_default_memory_pool().total_bytes())


def check_pair(case, control, candidate, seed, limit):
    labels = (control, candidate)
    assert case["seed"] == seed and case["order"] == orders(labels, seed)
    assert case["warmups"] == 1 and 0 < case["pool_bytes"] <= limit * 2**30
    assert 0 < case["norm"] < float("inf")
    assert set(case["errors"]) == set(labels) and case["replay"] == case["errors"]
    for error in case["errors"].values():
        assert 0 <= error["relative"] < sm.TOLERANCE and 0 <= error["max_abs"] < float("inf")
    for clock in ("gpu_ms", "wall_ms"):
        assert set(case[clock]) == set(labels)
        for values in case[clock].values():
            assert len(values) == 8 and all(isfinite(x) and x > 0 for x in values)


def report(cases, control, candidate):
    for m in (candidate, control):
        print(m, "max relative error", max(c["errors"][m]["relative"] for c in cases))
    for clock in ("gpu_ms", "wall_ms"):
        values = {m: [v for c in cases for v in c[clock][m]] for m in (candidate, control)}
        savings = [100*(1-x/y) for x, y in zip(*values.values(), strict=True)]
        print(clock, {m: median(v) for m, v in values.items()},
              f"{median(savings):+.3f}% saved, {sum(x > 0 for x in savings)}/{len(savings)} wins")


def plans(candidate):
    selected = [p for p in cuda.circuits(3, K, None) if p[0] in (CONTROL, candidate)]
    return selected, {name: dict(block_products=r, tile=s, cu_sha256=sm.digest(code.encode()))
                      for name, r, s, code in selected}


def run(seed, candidate):
    from timing import cp
    host = cuda.inputs(3, K, None, seed)
    hashes = {k: sm.digest(x) for k, x in zip("ab", host)}
    a, b = map(cp.asarray, host)
    out = cp.empty_like(a)
    selected, maps = plans(candidate)
    scratch = [cp.empty(max(r*s*s for _, r, s, _ in selected), dtype="f") for _ in range(3)]
    built = {m: cuda.runner(cp, a, b, out, scratch, r, s, code) for m, r, s, code in selected}
    methods = {m: built[m] for m in (CONTROL, candidate)}
    return dict(time_pair(methods, a, b, out, seed), candidate=candidate, n=3*K, maps=maps,
                input_sha256=hashes)


def audit(data):
    env = data["environment"]
    assert data["source_sha256"] == sources()
    assert env["tf32"] is False and 7 * 2**30 <= env["free_start"] and env["limit_gib"] == 4
    assert env["device"] == "NVIDIA RTX A6000"
    prior = json.loads((HERE / "structured-a6000.json").read_text())
    cases = data["cases"]
    for case, (seed, candidate) in zip(cases, product(SEEDS, CANDIDATES), strict=True):
        ref, = (r for r in prior["cases"] if r["tile"] == K and r["upper"] is None and r["seed"] == seed)
        assert case["candidate"] == candidate and case["n"] == 3*K
        assert case["input_sha256"] == ref["input_sha256"]
        assert case["maps"] == plans(candidate)[1] == {m: ref["maps"][m] for m in (CONTROL, candidate)}
        check_pair(case, CONTROL, candidate, seed, 4)
        for m, err in case["errors"].items():
            assert err["relative"] == ref["gpu_error"][m]["relative_frobenius"]
            assert err["max_abs"] == ref["gpu_error"][m]["max_absolute"]
    for candidate in CANDIDATES:
        report([c for c in cases if c["candidate"] == candidate], CONTROL, candidate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--check", type=Path, nargs="?", const=HERE / "dense-pairs-a6000.json")
    args = parser.parse_args()
    if not __debug__ or (args.output and args.output.exists()):
        parser.error("enable assertions and choose a new output path")
    if args.check:
        audit(json.loads(args.check.read_text()))
    else:
        import timing
        result = dict(environment=timing.guard(4), source_sha256=sources(), cases=[])
        for seed, candidate in product(SEEDS, CANDIDATES):
            result["cases"].append(run(seed, candidate))
            timing.cp.get_default_memory_pool().free_all_blocks()
        audit(result)
        with args.output.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
