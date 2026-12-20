"""Native end-to-end timing for the two LITA-32 levels in retained-advantage.md."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
import statistics
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from counts import lita_cost, lita_cover
from matched_tables import build

ROOT = Path(__file__).resolve().parent
R = 14180
LIMIT = 2e-4


def schedule(sides, ratios, capacity):
    if not np.all(np.abs(ratios) == 1):
        raise ValueError("this implementation requires signed-unit ratios")
    terms = sides.copy()
    terms[:, 0] = np.arange(R)
    if not (np.all(terms[-10:, 1:3] == 1) and np.all(terms[-10:, 5:] == 1)):
        raise ValueError("trace supports must be isolated")
    # Keep adjacent members of a component in one chunk. The ten final
    # terms are isolated. They must be together in their original order.
    ids = np.argsort(sides[:-10, 0], kind="stable")
    ids = np.concatenate((ids, np.arange(R-10, R)))
    chunks = []
    pos = np.argsort(ids)
    order = terms[ids].copy()
    start = 0
    while start < R:
        end = min(start+capacity, R)
        if end < R:
            end = min(end, R-10)
            while sides[ids[end], 0] == sides[ids[end-1], 0]:
                end -= 1
        if not start < end:
            raise ValueError("insufficient chunk capacity")
        lines = order[start:end, 3:5]
        lines[:] = pos[lines]-start
        if np.min(lines)<0 or np.max(lines)>=end-start:
            raise ValueError("a representative crossed a chunk boundary")
        chunks.append((start,end-start))
        start = end
    # Audit the actual number of representatives, including the deleted
    # last trace edge on both levels. Equal-size tuples use the right side.
    hist = {}
    for i, nl, nr, u, v, _, _ in terms[:-1].tolist():
        key = nl, nr, i == u, i == v
        hist[key] = hist.get(key, 0) + 1
    count = sum(a*b for (l,r,u,v),a in hist.items() for (m,n,x,y),b in hist.items()
                if ((u and x) if l*m < r*n else (v and y)))
    if count != lita_cover(2):
        raise ArithmeticError("incorrect number of shared corrections")
    return terms, order, chunks


def stages(k, chunks, shared):
    d = k*k
    h = k*(k-1)//2
    t = d*1024
    nl, ns = 1190, 1175
    result = []

    def stage(name, threads, buffers, *params, split=False):
        spec = dict(name=name, source="run.metal", buffers=buffers.split(), threads=threads)
        if params:
            spec["params"] = params
        if split:
            spec["split_after"] = True
        result.append(spec)

    stage("first_lift", nl*t, "a b L la lb")
    stage("pair_map", ns*t, "la lb S sa sb", t, split=True)
    for start, batch in chunks:
        stride = d*batch
        args = start,batch
        stage("expand_terms", batch*t, "sa sb U V order x y", *args)
        stage("second_lift", nl*stride, "x y L ma mb", *args)
        stage("pair_map", ns*stride, "ma mb S x y", stride)
        inputs = "x y U V order inner q"
        if shared:
            stage("shared_pairs", R*batch, inputs, *args)
            stage("trace_inner", h*batch, "q order", *args)
            if start+batch == R:
                stage("trace_outer", R*h, "q inner", *args)
        stage("shared" if shared else "independent", R*batch, inputs+" gates balance", *args)
        stage("gather_map", ns*stride, "gates Wt x", stride)
        stage("gather_map", nl*stride, "x St ma", stride)
        stage("inner_finish", batch*t, "ma Lt z order", *args, split=True)
    stage("gather_map", ns*t, "z Wt sa", t)
    stage("gather_map", nl*t, "sa St la", t)
    stage("outer_finish", 1024*t, "la Lt out")
    return result


def run_case(binary, k, tables, metadata, rounds, warmups):
    import torch

    n = k*1024
    seed = 20261219+n+1
    gen = torch.Generator().manual_seed(seed)
    a, b = [torch.randn((n, n), dtype=torch.complex64, generator=gen).numpy() for _ in range(2)]
    capacity = 256
    terms, order, chunks = schedule(*metadata, capacity)
    h = k*(k-1)//2
    t, stride = 1024*k*k, capacity*k*k
    buffers = dict(out=n*n*8, la=1190*t*16, lb=1190*t*16, sa=1175*t*16, sb=1175*t*16,
                   ma=1190*stride*16, mb=1190*stride*16, x=1175*stride*16, y=1175*stride*16,
                   z=R*t*16, gates=R*stride*16, q=R*h*capacity*16)
    methods = {label: stages(k, chunks, label == "shared") for label in ("independent","shared")}
    # Alternate the first label within each consecutive pair of rounds.
    rng = random.Random(seed)
    trials = []
    for _ in range(rounds//2):
        labels = list(methods)
        rng.shuffle(labels)
        trials.extend([labels, labels[::-1]])
    hashes = {}
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        for key, data in dict(**tables, inner=terms, order=order, a=a, b=b).items():
            buffers[key] = key+".dat"
            data.tofile(path/buffers[key])
            hashes[key] = sha256(data).hexdigest()
        src = "#include <metal_stdlib>\nusing namespace metal;\n"
        src += (ROOT/"compensated.metal").read_text()+f"\n#define K {k}u\n"
        src += (ROOT/"matched.metal").read_text()
        (path/"run.metal").write_text(src)
        hashes["run.metal"] = sha256(src.encode()).hexdigest()
        plan = dict(warmups=warmups, order=trials, buffers=buffers, methods=methods)
        (path/"plan.json").write_text(json.dumps(plan))
        print(f"Running {n} square with {len(trials)} paired rounds", flush=True)
        subprocess.run([binary], cwd=path, check=True)
        result = json.loads((path/"results.json").read_text())
        ref = a.astype(np.complex128) @ b.astype(np.complex128)
        norm = np.linalg.norm(ref)
        errors = {}
        for label in methods:
            y = np.fromfile(path/(label+".bin"), dtype=np.complex64).reshape(ref.shape)
            diff = y-ref
            err = float(np.linalg.norm(diff)/norm)
            if not np.isfinite(err):
                raise ArithmeticError(f"non-finite result in {label}")
            errors[label] = dict(relative_frobenius=err, max_abs=float(np.abs(diff).max()),
                                 passed=err<LIMIT, output_sha256=sha256(y).hexdigest())
    # Keep a hash of the expanded stage lists. They repeat across chunks.
    hashes["methods"] = sha256(json.dumps(result.pop("methods"), sort_keys=True).encode()).hexdigest()
    timings = {}
    for key in ("samples_ms", "submit_ms"):
        if rounds:
            samples = result[key]
            baseline, shared = [samples[x] for x in methods]
            ratios = [s/b for s,b in zip(shared,baseline,strict=True)]
            timings[key] = dict(median_ms={l:statistics.median(s) for l,s in samples.items()},
                                median_shared_over_independent=statistics.median(ratios),
                                shared_wins=sum(r<1 for r in ratios))
    result.update(n=n, seed=seed, sha256=hashes, errors=errors, timings=timings,
                  chunk_capacity=capacity, chunks=len(chunks),
                  input_dependent_complex_products=dict(independent=R*R*(k*k+k*h+h),
                                                         shared=lita_cost(2,k)))
    print(errors, timings, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, help="reusable matched_tables.save() archive")
    parser.add_argument("--sizes", type=int, nargs="+", choices=(2048,3072,4096),
                        default=[2048,3072,4096])
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--unscaled", action="store_true",
                        help="diagnostic only, set the reciprocal scales to one")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rounds<0 or args.rounds%2 or args.warmups<1:
        parser.error("expected a nonnegative even round count and at least one warmup")
    runner = ROOT/"native_runner.mm"
    report = dict(start_utc=datetime.now(timezone.utc).isoformat(), balanced=not args.unscaled,
                  runner_sha256=sha256(runner.read_bytes()).hexdigest(),
                  relative_frobenius_limit=LIMIT, cases=[])
    if args.tables:
        with np.load(args.tables, allow_pickle=False) as z:
            tables = {key:z[key] for key in "L S U V Wt St Lt balance".split()}
            metadata = z["sides"], z["ratios"]
    else:
        tables, *metadata = build()
    if args.unscaled:
        tables["balance"] = np.ones(R, dtype=np.float32)
    with TemporaryDirectory() as tmp:
        binary = Path(tmp)/"run"
        subprocess.run(["clang++", "-std=c++17", "-O2", "-fobjc-arc", "-framework", "Foundation",
                        "-framework", "Metal", "-framework", "MetalPerformanceShaders",
                        str(runner), "-o", str(binary)], check=True)
        for n in args.sizes:
            result = run_case(binary, n//1024, tables, metadata, args.rounds, args.warmups)
            report["cases"].append(result)
            report["end_utc"] = datetime.now(timezone.utc).isoformat()
            if args.output:
                args.output.write_text(json.dumps(report, sort_keys=True, indent=2)+"\n")
    if any(not y["passed"] for c in report["cases"] for y in c["errors"].values()):
        raise SystemExit("One or more methods failed the common accuracy requirement.")


if __name__ == "__main__":
    main()
