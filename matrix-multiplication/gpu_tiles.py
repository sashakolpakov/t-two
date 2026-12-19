"""Benchmark complex64 tile formulas or the three-real-product formula on MPS.

The two block versions differ only in their exact 48-term coefficient lists.
Each uses one Metal kernel to build both operand batches, one torch.bmm call
for the tile products, and one Metal kernel to sum the sixteen output blocks.
The Gauss variants pack the real inputs on device, use either batched or
separate float32 GEMMs and recombine complex outputs on device. The native
baseline uses one torch.mm call, also with a preallocated output. Hybrid
mode fuses the tile preparation with the 3M pack and reconstructs complex
tile products inside the output-summation shader.
"""
import argparse
from datetime import datetime, timezone
import itertools
import json
import os
import platform
from pathlib import Path
import random
import statistics
import subprocess
import time

import torch

from catalogue import load_scheme, verify
from tile_basis import normalize, sparse_outer


def sum_expression(terms):
    pieces = []
    for weight, variable in terms:
        if not weight:
            continue
        value = variable if abs(weight) == 1 else f"({float(abs(weight))}f*{variable})"
        if weight < 0:
            pieces.append("-"+value)
        else:
            pieces.append(("+" if pieces else "")+value)
    return " ".join(pieces)


def make_shaders(scheme, n, real_batches=False):
    k = n//4
    batch_size = 48*k*k
    storage = "float" if real_batches else "float2"
    offset = [n*k*r+k*c for r in range(4) for c in range(4)]
    prepare = []
    for t, (u,v,_) in enumerate(scheme):
        a = sum_expression((w, f"A[base+{off}]") for w,off in zip(u, offset))
        b = sum_expression((w, f"B[base+{off}]") for w,off in zip(v, offset))
        if real_batches:
            assign = f"""float2 x={a}, y={b};
                left[id]=x.x; right[id]=y.x;
                left[id+{batch_size}]=x.y; right[id+{batch_size}]=y.y;
                left[id+{2*batch_size}]=x.x+x.y; right[id+{2*batch_size}]=y.x+y.y;"""
        else:
            assign = f"left[id]={a}; right[id]={b};"
        prepare.append(f"case {t}: {{ {assign} break; }}")
    gather = []
    for r in range(4):
        for c in range(4):
            weights = [term[2][4*c+r] for term in scheme]
            if real_batches:
                terms = ((w, f"unpack_product(products,inside+{t*k*k})") for t,w in enumerate(weights))
            else:
                terms = ((w, f"products[inside+{t*k*k}]") for t,w in enumerate(weights))
            y = sum_expression(terms)
            gather.append(f"case {4*r+c}: out[id]={y}; break;")
    source = f"""
    inline float2 unpack_product(device const float* products, uint i) {{
        float p=products[i], q=products[i+{batch_size}], r=products[i+{2*batch_size}];
        return float2(p-q,(r-p)-q);
    }}
    kernel void prepare(device const float2* A, device const float2* B, device {storage}* left,
                        device {storage}* right, uint id [[thread_position_in_grid]]) {{
        uint inside = id % {k*k};
        uint base = (inside / {k})*{n} + inside % {k};
        switch(id / {k*k}) {{ {" ".join(prepare)} }}
    }}
    kernel void gather(device const {storage}* products, device float2* out,
                       uint id [[thread_position_in_grid]]) {{
        uint row = id / {n}, col = id % {n};
        uint inside = (row % {k})*{k} + col % {k};
        switch(4*(row/{k})+col/{k}) {{ {" ".join(gather)} }}
    }}
    """
    return torch.mps.compile_shader(source)


def timed(call):
    torch.mps.synchronize()
    start = time.perf_counter_ns()
    call()
    torch.mps.synchronize()
    return (time.perf_counter_ns()-start)/1e6


def gauss_calls(a, b, out):
    n = a.shape[0]
    size = n*n
    packed_a, packed_b, products = [torch.empty((3,n,n), device="mps", dtype=torch.float32)
                                    for _ in range(3)]
    # Take matrix views before timing. Packing reads the complex input on
    # every invocation, and the timed unpack kernel writes all complex entries.
    separate = tuple(zip(packed_a.unbind(), packed_b.unbind(), products.unbind()))
    shader = torch.mps.compile_shader(f"""
    kernel void pack(device const float2* A, device const float2* B, device float* X,
                     device float* Y, uint id [[thread_position_in_grid]]) {{
        float2 a=A[id], b=B[id];
        X[id]=a.x; X[id+{size}]=a.y; X[id+{2*size}]=a.x+a.y;
        Y[id]=b.x; Y[id+{size}]=b.y; Y[id+{2*size}]=b.x+b.y;
    }}
    kernel void unpack(device const float* P, device float2* C,
                       uint id [[thread_position_in_grid]]) {{
        float p=P[id], q=P[id+{size}], r=P[id+{2*size}];
        C[id]=float2(p-q, (r-p)-q);
    }}
    """)

    def batched():
        shader.pack(a,b,packed_a,packed_b,threads=size)
        torch.bmm(packed_a,packed_b,out=products)
        shader.unpack(products,out,threads=size)

    def sequential():
        shader.pack(a,b,packed_a,packed_b,threads=size)
        for x,y,p in separate:
            torch.mm(x,y,out=p)
        shader.unpack(products,out,threads=size)

    return {"gauss_bmm": batched, "gauss_3mm": sequential}


def tile_calls(a, b, out, schemes, real_batches=False):
    n = a.shape[0]
    k = n//4
    batch = 144 if real_batches else 48
    dtype = torch.float32 if real_batches else torch.complex64
    left, right, products = [torch.empty((batch,k,k), dtype=dtype, device="mps")
                             for _ in range(3)]
    def make_call(scheme):
        lib = make_shaders(scheme,n,real_batches)

        def blocked():
            lib.prepare(a,b,left,right,threads=48*k*k)
            torch.bmm(left,right,out=products)
            lib.gather(products,out,threads=n*n)
        return blocked

    return {label: make_call(scheme) for label, scheme in schemes.items()}


def bench(schemes, n, seed, rounds, hybrid=False):
    gen = torch.Generator().manual_seed(seed)
    a0, b0 = [torch.randn((n,n), generator=gen, dtype=torch.complex64) for _ in range(2)]
    ref = torch.mm(a0.to(torch.complex128), b0.to(torch.complex128))
    a, b = a0.to("mps"), b0.to("mps")
    out = torch.empty_like(a)
    calls = {"native": lambda: torch.mm(a,b,out=out)}
    if hybrid:
        # Faster standalone median at each size in the separate Gauss run.
        standalone = "gauss_3mm" if n == 2048 else "gauss_bmm"
        calls[standalone] = gauss_calls(a,b,out)[standalone]
        calls.update({f"hybrid_{name}": call for name,call in
                      tile_calls(a,b,out,schemes,real_batches=True).items()})
    else:
        calls.update(gauss_calls(a,b,out) if schemes is None else tile_calls(a,b,out,schemes))
    errors = {}
    for label, call in calls.items():
        for _ in range(3):
            timed(call)
        diff = out.cpu().to(torch.complex128) - ref
        rel = (torch.linalg.vector_norm(diff)/torch.linalg.vector_norm(ref)).item()
        if not rel < 2e-4:
            raise ValueError(f"{label} failed numeric check: {rel}")
        errors[label] = {"relative_frobenius": rel, "max_abs": diff.abs().max().item()}

    # Balance the positions of methods in complete interleaving cycles.
    rng = random.Random(seed)
    timings = {key: [] for key in calls}
    groups = []
    if hybrid:
        # Three randomized Latin squares for twelve rounds of four routes.
        while len(groups) < rounds:
            labels = list(calls)
            rng.shuffle(labels)
            rows = [labels[i:]+labels[:i] for i in range(len(labels))]
            rng.shuffle(rows)
            groups.extend(rows)
    else:
        for _ in range((rounds+5)//6):
            orders = list(itertools.permutations(calls))
            rng.shuffle(orders)
            groups.extend(orders)
    for order in groups[:rounds]:
        for label in order:
            timings[label].append(timed(calls[label]))
    return {"n": n, "inner": n if schemes is None else n//4, "seed": seed, "order": groups[:rounds],
            "samples_ms": timings, "median_ms": {key: statistics.median(s) for key,s in timings.items()},
            "errors_vs_cpu_complex128": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=(256,512,1024))
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--strategy", choices=("tiles", "gauss", "hybrid"), default="tiles")
    args = parser.parse_args()
    if any(n <= 0 or (args.strategy!="gauss" and n%4) for n in args.sizes) or args.rounds < 3:
        parser.error("use positive sizes, multiples of four for tiles, and at least three rounds")
    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK","0") != "0":
        parser.error("requires the MPS device and CPU fallback disabled")
    schemes = None
    if args.strategy != "gauss":
        outer = load_scheme(4)
        schemes = {"raw": [normalize(term) for term in outer], "sparse": sparse_outer(outer)}
        for scheme in schemes.values():
            verify(4,scheme)
    result = {"utc": datetime.now(timezone.utc).isoformat(),
              "gpu": torch.backends.mps.get_name(), "chip": subprocess.check_output(
                  ["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
              "macos": platform.mac_ver()[0], "torch": str(torch.__version__),
              "backend": "PyTorch MPS", "dtype": "complex64", "warmups_per_method": 3,
              "timing": "synchronized wall ms per resident-input product, output and workspace preallocated",
              "method_order": "randomly permuted blocks of all six call orders",
              "validation": "CPU complex128 reference product of the exact same complex64 inputs",
              "results": []}
    if args.strategy != "gauss":
        result["catalogue"] = "Lille 4x4x4, SHA-256 pinned in catalogue.py"
        result["coefficient_normalization"] = "unit-maximizing gauge for raw and sparse"
    else:
        result["gauss"] = "three FP32 real products; complex64 input pack and output recombination timed"
    if args.strategy == "hybrid":
        result["method_order"] = "randomized 4x4 Latin squares"
        result["hybrid"] = "fused 48-tile prep and 3M pack, batch of 144 real GEMMs, fused 3M recombination and output sum"
        result["standalone"] = "separate 3M at 2048, batched 3M otherwise, selected from gpu-gauss-result.json"
    with torch.inference_mode():
        for n in args.sizes:
            row = bench(schemes,n,n+1729,args.rounds,hybrid=args.strategy=="hybrid")
            result["results"].append(row)
            print(n,row["median_ms"],row["errors_vs_cpu_complex128"],flush=True)
    if args.output:
        args.output.write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
