"""Compare batched small square complex matrix products on Apple Metal."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import random
import statistics

import torch

import catalogue
from curve_corrections import check_curve
from gpu_tiles import timed
import lita_factored
import orbit_kernel
from tile_basis import sparse_outer


def direct_source(n):
    """A conventional complex dot product per thread with 16x16 tiles."""
    tiles = n // 16
    return f"""
    using namespace metal;
    kernel void direct(device const float2 *a, device const float2 *b, device float2 *out,
                       uint group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]]) {{
        uint start=(group/{tiles*tiles})*{n*n};
        uint i=16*((group/{tiles})%{tiles})+lane/16, j=16*(group%{tiles})+lane%16;
        threadgroup float2 x[256], y[256];
        float2 z=0;
        for (uint k=0; k<{n}; k+=16) {{
            if (k) threadgroup_barrier(mem_flags::mem_threadgroup);
            x[lane]=a[start+i*{n}+k+lane%16];
            y[lane]=b[start+(k+lane/16)*{n}+j];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint t=0; t<16; ++t) {{
                float2 u=x[16*(lane/16)+t], v=y[16*t+lane%16];
                z+=float2(u.x*v.x-u.y*v.y,u.x*v.y+u.y*v.x);
            }}
        }}
        out[start+i*{n}+j]=z;
    }}
    """


def direct_call(a, b, out):
    lib = torch.mps.compile_shader(direct_source(a.shape[1]))
    return lambda: lib.direct(a, b, out, threads=a.numel(), group_size=256)


def exact_probes(scheme):
    """Exercise every quadratic coefficient of the 16x16 circuit in small batches."""
    # For a homogeneous quadratic, values at e_i and e_i+e_j determine all
    # coefficients. Only a matched pair A_ij, B_jk produces a nonzero entry.
    indices = torch.triu_indices(512, 512)
    count = indices.shape[1]
    for start in range(0, count, 2048):
        p, q = indices[:, start:start+2048]
        rows = torch.arange(len(p))
        data = torch.zeros((len(p), 512), dtype=torch.complex64)
        data[rows, p] = 1
        data[rows, q] = 1
        expected = torch.zeros((len(p), 16, 16), dtype=torch.complex64)
        match = (p < 256) & (q >= 256) & (p % 16 == (q-256)//16)
        expected[rows[match], p[match]//16, q[match]%16] = 1
        a, b = (v.contiguous().view(-1, 16, 16).to("mps") for v in data.chunk(2, dim=1))
        out = torch.empty_like(a)
        for shared in (False, True):
            out.fill_(float("nan"))
            orbit_kernel.make_call(a, b, out, scheme, shared)()
            if not torch.equal(out.cpu(), expected):
                raise ArithmeticError(f"GPU coordinate probes failed at offset {start}, shared={shared}")
    return count


def measure(calls, out, reference, seed, cycles):
    errors = {}
    for label, call in calls.items():
        out.fill_(float("nan"))
        for _ in range(3):
            timed(call)
        diff = out.cpu().to(torch.complex128) - reference
        rel = (diff.norm()/reference.norm()).item()
        if not rel < 2e-4:
            raise ArithmeticError(f"{label} output check failed with relative error {rel}")
        errors[label] = dict(relative_frobenius=rel, max_abs=diff.abs().max().item())

    rng = random.Random(seed)
    samples = {label: [] for label in calls}
    orders = []
    for _ in range(cycles):
        labels = list(calls)
        rng.shuffle(labels)
        rows = [labels[i:] + labels[:i] for i in range(len(labels))]
        rng.shuffle(rows)
        orders.extend(rows)
    for order in orders:
        for label in order:
            samples[label].append(timed(calls[label]))
    medians = {k: statistics.median(s) for k, s in samples.items()}
    return dict(median_ms=medians, errors=errors, samples_ms=samples, order=orders)


def bench(scheme, lita, n, batch, cycles):
    seed = 20261219 + n + batch
    gen = torch.Generator().manual_seed(seed)
    inputs = [torch.randn((batch, n, n), dtype=torch.complex64, generator=gen) for _ in range(2)]
    ref = torch.bmm(*(x.to(torch.complex128) for x in inputs))
    a, b = (x.to("mps") for x in inputs)
    out = torch.empty_like(a)
    calls = {
        "native": lambda: torch.bmm(a, b, out=out),
        "direct": direct_call(a, b, out),
        "independent": orbit_kernel.make_call(a, b, out, scheme, False),
        "orbits": orbit_kernel.make_call(a, b, out, scheme, True),
        "lita": lita_factored.make_call(a, b, out, lita),
        "lita_packed": lita_factored.make_call(a, b, out, lita, packed=True),
    }
    result = measure(calls, out, ref, seed, cycles)
    print(n, batch, {k: round(v, 4) for k, v in result["median_ms"].items()}, flush=True)
    return dict(n=n, batch=batch, seed=seed, **result)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cycles", type=int, default=4)
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("choose at least one interleaving cycle")
    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        parser.error("requires Apple MPS with CPU fallback disabled")
    check_curve()
    scheme = sparse_outer(catalogue.load_scheme(4))
    catalogue.verify(4, scheme)
    probes = exact_probes(scheme)
    print(f"Both 16x16 kernels passed all {probes} coordinate probes.", flush=True)
    result = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "device": torch.backends.mps.get_name(),
        "macos": platform.mac_ver()[0],
        "torch": str(torch.__version__),
        "dtype": "complex64",
        "timing": "synchronized wall milliseconds per resident batch, preallocated output and workspace",
        "order": "randomized Latin squares after three warmups per method",
        "validation": "relative Frobenius error across whole batch vs same inputs on CPU complex128",
        "gpu_quadratic_probes_per_16_kernel": probes,
        "lita_generator_sha256": lita_factored.DIGEST,
        "results": [],
    }
    for n, batches in [(16, (256, 2048, 8192)), (32, (64, 512, 1024))]:
        lita = lita_factored.load_scheme(n)
        for batch in batches:
            result["results"].append(bench(scheme, lita, n, batch, args.cycles))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
