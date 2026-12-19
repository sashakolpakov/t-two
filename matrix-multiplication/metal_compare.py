"""Native Metal comparisons. Python prepares fixtures and validates outputs only."""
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
import torch

import catalogue
import lita_factored
import lita_single
import lita_tiles
from orbit_bench import direct_source
import orbit_kernel
from tile_basis import sparse_outer


TABLES = "L S U V Wt St Lt".split()
PLANES = {
    "four": (["v.x", "v.y", "v.x", "v.y"], ["v.x", "v.y", "v.y", "v.x"],
             "p0-p1", "p2+p3"),
    "gauss": (["v.x", "v.y", "v.x+v.y"], None, "p0-p1", "p2-p0-p1"),
    "pencil": (["v.y", "v.x+c*v.y", "v.x-c*v.y"], None,
               "0.5f*(p1+p2)-(4.0f/3.0f)*p0", "(p1-p2)*0.8660254037844386f"),
    "pencil_four": (["v.y", "v.x+c*v.y", "v.x-c*v.y", "v.x"], None,
                    "p3-p0", "(p1-p2)*0.8660254037844386f"),
}


def planar_source(label, m, k, n):
    a, b, re, im = PLANES[label]

    def store(dst, stride, values):
        return "\n".join(f"{dst}[i+{j*stride}u]={v};" for j, v in enumerate(values))

    load = "\n".join(f"float p{j}=z[i+{j*m*n}u];" for j in range(len(a)))
    return f"""
    using namespace metal;
    kernel void prepare(device const float2 *a, device const float2 *b,
                        device float *x, device float *y,
                        uint i [[thread_position_in_grid]]) {{
        const float c=0.5773502691896258f;
        if (i<{m*k}u) {{
            float2 v=a[i];
            {store('x', m*k, a)}
        }}
        if (i<{k*n}u) {{
            float2 v=b[i];
            {store('y', k*n, b or a)}
        }}
    }}
    kernel void recover(device const float *z, device float2 *out,
                        uint i [[thread_position_in_grid]]) {{
        {load}
        out[i]=float2({re},{im});
    }}
    """


def rounds(labels, seed, cycles):
    """Balanced positions and ordered adjacent pairs within each square."""
    rng = random.Random(seed)
    m = len(labels)
    zigzag = [-i//2 if i % 2 == 0 else (i+1)//2 for i in range(m)]
    order = []
    for _ in range(cycles):
        names = list(labels)
        rng.shuffle(names)
        rows = [[names[(i+j) % m] for j in zigzag] for i in range(m)]
        if m % 2:
            rows += [row[::-1] for row in rows]
        rng.shuffle(rows)
        order.extend(rows)
    return order


def gemm(m, k, n, batch):
    return dict(gemm=[m, k, n, batch], buffers=["X", "Y", "Z"])


class Plan:
    def __init__(self, path, a, b):
        self.path = path
        self.buffers = dict(out=a.shape[0]*a.shape[1]*b.shape[2]*8)
        self.methods = {}
        self.hashes = {}
        self.upload("a", a)
        self.upload("b", b)

    def upload(self, key, data):
        self.buffers[key] = key + ".dat"
        assert data.flags.c_contiguous
        data.tofile(self.path / self.buffers[key])
        self.hashes[key] = sha256(data).hexdigest()

    def tables(self, scheme):
        for key, table in zip(TABLES, scheme[4:], strict=True):
            self.upload(key+str(scheme[0]), table.numpy())

    def workspace(self, **sizes):
        for key, size in sizes.items():
            self.buffers[key] = max(self.buffers.get(key, 0), size)

    def shader(self, label, source, base=None):
        path = self.path / (label + ".metal")
        if path.exists():
            raise ValueError("duplicate source label")
        path.write_text("#include <metal_stdlib>\n" + source)
        self.hashes[path.name] = sha256(path.read_bytes()).hexdigest()

        def stage(name, threads, args):
            buffers = [s+str(base) if s in TABLES else s for s in args.split()]
            return dict(source=path.name, name=name, threads=threads, buffers=buffers)
        return stage

    def large(self, m, k, n, schemes):
        assert m == k
        for label, (values, *_) in PLANES.items():
            r = len(values)
            self.workspace(X=r*m*k*4, Y=r*k*n*4, Z=r*m*n*4)
            stage = self.shader(label, planar_source(label, m, k, n))
            self.methods[label] = [stage("prepare", max(m*k, k*n), "a b X Y"),
                                   gemm(m, k, n, r), stage("recover", m*n, "Z out")]
        for size, scheme in schemes.items():
            self.tables(scheme)
            _, nl, ns, rank = scheme[:4]
            assert k % size == n % size == 0
            t, w = k // size, n // size
            h, j = t*t, t*w
            d = max(h, j)
            self.workspace(la=8*nl*d, lb=8*nl*j, sa=8*ns*d, sb=8*ns*j,
                           X=12*rank*h, Y=12*rank*j, Z=12*rank*j)
            for pencil in (False, True):
                label = f"lita{size}" + ("_pencil" if pencil else "")
                source = lita_tiles.source(size, t, nl, ns, rank, w, pencil=pencil)
                stage = self.shader(label, source, size)
                self.methods[label] = [
                    stage("lift_tiles", nl*d, "a b L la lb"),
                    stage("adjust_tiles", ns*d, "la lb S sa sb"),
                    stage("gates3", rank*d, "sa sb U V X Y"),
                    gemm(t, t, w, 3*rank),
                    stage("gather3", ns*j, "Z Wt sa"),
                    stage("gather", nl*j, "sa St la"),
                    stage("finish_tiles", size*size*j, "la Lt out")]

    def small(self, batch, scheme, outer):
        self.tables(scheme)
        n, nl, ns, rank = scheme[:4]
        for label, shared in [("orbits", True), ("independent", False)]:
            stage = self.shader(label, orbit_kernel.source(n, outer, shared))
            self.methods[label] = [stage("orbit", batch*256, "a b out")]
        stage = self.shader("direct", direct_source(n))
        self.methods["direct"] = [stage("direct", batch*n*n, "a b out")]
        source, scratch = lita_single.source(*scheme[:4])
        stage = self.shader("single", source, n)
        args = "a b out L S U V Wt St Lt" + (" z" if scratch else "")
        self.methods["single"] = [stage("lita_single", batch*256, args)]
        self.workspace(la=8*nl*batch, lb=8*nl*batch, sa=8*ns*batch, sb=8*ns*batch,
                       z=8*rank*batch)
        stage = self.shader("factored", lita_factored.source(n, batch), n)
        post = [stage("adjust", ns*batch, "la lb S sa sb"),
                stage("gates", rank*batch, "sa sb U V z"),
                stage("gather", ns*batch, "z Wt sa"),
                stage("gather", nl*batch, "sa St la"),
                stage("finish", n*n*batch, "la Lt out")]
        self.methods["factored"] = [stage("lift", nl*batch, "a b L la lb")] + post
        self.methods["packed"] = [
            stage("pack", ((batch+15)//16)*16*n*n, "a b sa sb"),
            stage("adjust", nl*batch, "sa sb L la lb")] + post


def measure(binary, shape, schemes, outer, smoke):
    batch, m, k, n = shape
    print("Running", shape, flush=True)
    small = batch > 1
    seed = 20261219 + n + batch
    gen = torch.Generator().manual_seed(seed)
    a, b = [torch.randn(s, dtype=torch.complex64, generator=gen).numpy()
            for s in [(batch, m, k), (batch, k, n)]]
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        plan = Plan(path, a, b)
        if small:
            plan.small(batch, schemes[n], outer)
        else:
            plan.large(m, k, n, schemes)
        order = rounds(plan.methods, seed, 1 if smoke else (6 if small else 2))
        spec = dict(warmups=1 if smoke else 3, order=order, buffers=plan.buffers,
                    methods=plan.methods)
        (path/"plan.json").write_text(json.dumps(spec))
        subprocess.run([binary], cwd=path, check=True)
        result = json.loads((path/"results.json").read_text())
        ref = a.astype(np.complex128) @ b.astype(np.complex128)
        norm = np.linalg.norm(ref)
        errors = {}
        for label in plan.methods:
            y = np.fromfile(path/(label+".bin"), dtype=np.complex64).reshape(ref.shape)
            diff = y - ref
            err = float(np.linalg.norm(diff)/norm)
            errors[label] = dict(relative_frobenius=err, max_abs=float(np.abs(diff).max()),
                                 passed=err < 2e-4)
            if not np.isfinite(err):
                raise ArithmeticError(f"{label} produced non-finite output")
        medians = {k: statistics.median(v) for k, v in result["samples_ms"].items()}
        result.update(shape=shape, seed=seed, sha256=plan.hashes, errors=errors, median_ms=medians)
        print(medians, "max relative error", max(x["relative_frobenius"] for x in errors.values()),
              flush=True)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full-4096", action="store_true",
                      help="Only the 4096 square, including LITA-32 (~9 GiB GPU buffers)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    runner = Path(__file__).with_name("native_runner.mm").resolve()
    report = dict(start_utc=datetime.now(timezone.utc).isoformat(), smoke=args.smoke,
                  full_4096=args.full_4096, relative_error_limit=2e-4,
                  runner_sha256=sha256(runner.read_bytes()).hexdigest(),
                  generator_sha256=lita_factored.DIGEST, torch=torch.__version__, numpy=np.__version__,
                  shape_order=["batch", "M", "K", "N"], cases=[])
    with TemporaryDirectory() as tmp:
        binary = Path(tmp)/"run"
        subprocess.run(["clang++", "-std=c++17", "-O2", "-fobjc-arc", "-framework", "Foundation",
                        "-framework", "Metal", "-framework", "MetalPerformanceShaders",
                        str(runner), "-o", str(binary)], check=True)
        outer = None
        if not args.full_4096:
            outer = sparse_outer(catalogue.load_scheme(4))
            catalogue.verify(4, outer)
        schemes = {}
        for n, batches in [(16, [256, 2048, 8192]), (32, [64, 512, 1024])]:
            print("Preparing LITA", n, flush=True)
            schemes[n] = lita_factored.load_scheme(n)
            if args.full_4096:
                continue
            for batch in [32] if args.smoke else batches:
                report["cases"].append(measure(binary, (batch, n, n, n), schemes, outer, args.smoke))
        sizes = [(256, 256), (512, 128)] if args.smoke else [
            (1024, 1024), (2048, 128), (2048, 2048), (4096, 128), (4096, 4096)]
        for m, n in ([(4096, 4096)] if args.full_4096 else sizes):
            # Cap combined GPU storage at 7 GiB on this 24 GB shared-memory host.
            bases = {16: schemes[16]} if m == n == 4096 and not args.full_4096 else schemes
            report["cases"].append(measure(binary, (1, m, m, n), bases, outer, args.smoke))
    report["end_utc"] = datetime.now(timezone.utc).isoformat()
    if args.output:
        args.output.write_text(json.dumps(report, allow_nan=False, sort_keys=True) + "\n")
    failed = [(case["shape"], name) for case in report["cases"]
              for name, error in case["errors"].items() if not error["passed"]]
    if failed:
        raise SystemExit(f"Relative error at or above 2e-4 in {failed}")


if __name__ == "__main__":
    main()
