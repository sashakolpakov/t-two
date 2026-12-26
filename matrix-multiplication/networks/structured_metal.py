"""Pair structured and dense order-three block products with GPU-resident controls."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from itertools import chain, permutations, product
import json
from math import isfinite
from pathlib import Path
import platform
from random import Random
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from structured_cubes import gates, support
from order_three_cubature import edge, TRACE


HERE = Path(__file__).resolve().parent
RUNNER = HERE.parent / "native_runner.mm"
sys.path.insert(0, str(HERE.parent))
from check import CUBES, ORBITS, coordinate_form
BUILD = ["clang++", "-std=c++17", "-O2", "-fobjc-arc", "-framework", "Foundation",
         "-framework", "Metal", "-framework", "MetalPerformanceShaders"]
TOLERANCE = 3e-5


def digest(data):
    return sha256(data).hexdigest()


def paired_order(seed, cycles, methods):
    rng = Random(seed)
    order = []
    for _ in range(cycles):
        labels = list(methods)
        assert len(labels) == 4
        rng.shuffle(labels)
        balanced = [[labels[(i + shift) % 4] for i in (0, 1, 3, 2)] for shift in range(4)]
        rng.shuffle(balanced)
        order.extend(balanced)
    return order


def transforms(circuit, outer, tile):
    # Each signed address uses 1+offset, allowing a negative read at offset zero.
    size = outer*tile
    maps = [[], [], [[] for _ in range(outer**2)]]
    for gate, (left, right, output) in enumerate(circuit):
        for axis, form in enumerate((left, right)):
            maps[axis].append([sign*(1+i*tile*size+j*tile) for (i,j),sign in form.items()])
        for (i,j),sign in output.items():
            maps[2][outer*i+j].append(sign*(gate+1))
    return maps


def shader(maps, outer, tile, scales=None):
    declarations = []
    for label, rows in zip(("left", "right", "out"), maps):
        ptr = [0]
        items = []
        for row in rows:
            items.extend(row)
            ptr.append(len(items))
        for suffix, values in (("ptr", ptr), ("items", items)):
            declarations.append(f"constant int {label}_{suffix}[] = {{{','.join(map(str, values))}}};")
    pack_scale = unpack_scale = ""
    if scales is not None:
        # For the tetrahedron each noncentral form has coefficients +/-1/2 in all slots.
        values = ",".join(f"{s:.1f}f" for s in scales)
        declarations.append(f"constant float gate_scale[] = {{{values}}};")
        pack_scale = " * gate_scale[g]"
        unpack_scale = " * gate_scale[uint(abs(entry)-1)]"
    return """#include <metal_stdlib>
using namespace metal;
""" + "\n".join(declarations) + f"""
constant uint K = {tile}, N = {tile*outer}, Q = {outer};
inline float form(device const float* input, uint base, constant const int* ptr,
                  constant const int* items, uint row) {{
    float result = 0.0f;
    for (int i = ptr[row]; i < ptr[row+1]; ++i) {{
        int entry = items[i];
        float v = input[base + uint(abs(entry)-1)];
        result += entry > 0 ? v : -v;
    }}
    return result;
}}
kernel void pack(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                 device float* x [[buffer(2)]], device float* y [[buffer(3)]],
                 uint gid [[thread_position_in_grid]]) {{
    uint g = gid/(K*K), pos = gid%(K*K), base = (pos/K)*N + pos%K;
    x[gid] = form(a, base, left_ptr, left_items, g){pack_scale};
    y[gid] = form(b, base, right_ptr, right_items, g){pack_scale};
}}
kernel void unpack(device const float* products [[buffer(0)]], device float* out [[buffer(1)]],
                   uint gid [[thread_position_in_grid]]) {{
    uint row=gid/N, col=gid%N, dest=(row/K)*Q+col/K, pos=(row%K)*K+col%K;
    float value = 0.0f;
    for (int i=out_ptr[dest]; i<out_ptr[dest+1]; ++i) {{
        int entry=out_items[i];
        float x=products[uint(abs(entry)-1)*K*K+pos]{unpack_scale};
        value += entry>0 ? x : -x;
    }}
    out[gid]=value;
}}
"""


def cpu_replay(a, b, maps, q, k, scales=None):
    local = np.arange(k)[:,None]*len(a) + np.arange(k)
    packed = []
    for operand, forms in zip((a,b), maps[:2]):
        batches = np.zeros((len(forms), k, k), np.float32)
        for gate, row in enumerate(forms):
            for term in row:
                value = operand.ravel()[abs(term)-1 + local]
                batches[gate] += value if term > 0 else -value
            if scales is not None:
                batches[gate] *= scales[gate]
        packed.append(batches)
    products = packed[0] @ packed[1]
    output = np.zeros_like(a)
    for block, terms in enumerate(maps[2]):
        i,j = divmod(block,q)
        dest = output[i*k:(i+1)*k, j*k:(j+1)*k]
        for term in terms:
            value = products[abs(term)-1]
            if scales is not None:
                value = scales[abs(term)-1] * value
            dest += value if term > 0 else -value
    return output


def errors(output, reference):
    difference = output.astype(np.float64) - reference
    relative = float(np.linalg.norm(difference) / np.linalg.norm(reference))
    maximum = float(np.max(np.abs(difference)))
    if not np.isfinite(relative) or relative > TOLERANCE:
        raise ArithmeticError(f"Invalid full-product relative error {relative}")
    return {"relative_frobenius": relative, "max_absolute": maximum}


def dense_circuits():
    """Convert trace-tensor forms to bilinear gates, transposing the output slot."""
    def gate(forms):
        return [{(divmod(i,3)[::-1] if slot == 2 else divmod(i,3)): value
                 for i,value in enumerate(form) if value} for slot,form in enumerate(forms)]

    tetra = [gate((TRACE,)*3)]
    for i,j,k in permutations(range(4),3):
        forms = [tuple(x//2 for x in edge(s,t)) for s,t in ((i,j),(j,k),(k,i))]
        tetra.append(gate(forms))
    bilr = []
    terms = [(s,s,s) for s in CUBES]
    for a,b,c in ORBITS.values():
        terms.extend(((a,b,c),(b,c,a),(c,a,b)))
    for term in terms:
        forms = [coordinate_form(s) for s in term]
        bilr.append(gate([[form.get(i,0) for i in range(9)] for form in forms]))
    assert len(tetra) == 25 and len(bilr) == 23
    return tetra, bilr


def check_gates(circuit, scales, paths):
    """Test the entire bilinear array, including destinations and forbidden paths."""
    coefficients = Counter()
    for index, (left, right, out) in enumerate(circuit):
        # Each tetrahedral peripheral gate has three exact half factors.
        units = 8 if scales is None else {1.0: 8, 0.5: 1}[scales[index]]
        for (a, x), (b, y), (c, z) in product(left.items(), right.items(), out.items()):
            coefficients[a, b, c] += units * x * y * z
    wanted = {((i, h), (h, j), (i, j)): 8 for i, h, j in paths}
    if {key: value for key, value in coefficients.items() if value} != wanted:
        raise ArithmeticError("Wrong bilinear coefficients in benchmark plan")


def paired_stats(raw, methods, candidates, order):
    """Pair like-numbered rounds, even when the execution order changes."""
    if raw["order"] != order:
        raise ValueError("Native execution order differs from plan")
    results = {}
    for metric in ("samples_ms", "submit_ms"):
        samples = raw[metric]
        for method in methods:
            times = samples[method]
            if len(times) != len(order) or any(not isfinite(t) or t <= 0 for t in times):
                raise ValueError(f"Invalid {method} {metric} timings")
        results[metric] = {}
        for candidate in candidates:
            controls = {}
            for method in methods:
                if method == candidate:
                    continue
                ratios = [x / y for x, y in zip(samples[candidate], samples[method], strict=True)]
                controls[method] = {"median_ratio": median(ratios),
                                    "wins": sum(r < 1 for r in ratios), "rounds": len(ratios)}
            results[metric][candidate] = controls
    return results


def make_case(root, n, tile, upper, seed, cycles):
    d = n*tile
    dense = upper is None
    rng = np.random.default_rng(seed)
    a,b = [rng.standard_normal((d,d), dtype=np.float32) for _ in range(2)]
    for i in range(n):
        for j in range(n):
            section = np.s_[i*tile:(i+1)*tile, j*tile:(j+1)*tile]
            if not dense and abs(i-j) > 1:
                a[section] = 0
            if upper and i > j:
                b[section] = 0
    reference = a.astype(np.float64) @ b.astype(np.float64)
    a.tofile(root/"a.f32")
    b.tofile(root/"b.f32")
    if dense:
        tetra, bilr = dense_circuits()
        circuits = {"tetrahedron": (tetra,n,tile), "bilr": (bilr,n,tile)}
    else:
        classical = [({(i,h):1}, {(h,j):1}, {(i,j):1}) for i,h,j in sorted(support(n, upper))]
        circuits = {"structured": (list(gates(n, upper)),n,tile), "masked_classical": (classical,n,tile)}
    circuits["dense_strassen"] = (list(gates(2)), 2, d//2)
    methods = [*circuits,"dense_mps"]
    plan = {"buffers":{"a":"a.f32", "b":"b.f32", "out":4*d*d},
            "warmups":2, "order":paired_order(seed, cycles, methods), "methods":{}}
    info = {"suite":"dense" if dense else "structured", "outer":n,
            "tile":tile, "order":d, "upper":upper, "seed":seed,
            "input_sha256":{"a":digest(a.tobytes()), "b":digest(b.tobytes())},
            "maps":{}, "cpu_replay":{}}
    scratch = 0
    for label,(circuit,q,k) in circuits.items():
        maps = transforms(circuit,q,k)
        scales = [1.0]+[0.5]*24 if label == "tetrahedron" else None
        paths = (support(q, dense_left=True) if dense or label == "dense_strassen"
                 else support(q, upper))
        check_gates(circuit, scales, paths)
        msl = shader(maps,q,k,scales)
        source = label+".metal"
        (root/source).write_text(msl)
        threads = len(circuit)*k*k
        scratch = max(scratch,4*threads)
        info["maps"][label] = {"block_products":len(circuit), "tile":k,
                               "msl_sha256":digest(msl.encode())}
        plan["methods"][label] = [
            {"name":"pack", "source":source, "threads":threads, "buffers":["a","b","x","y"]},
            {"gemm":[k,k,k,len(circuit)], "buffers":["x","y","z"]},
            {"name":"unpack", "source":source, "threads":d*d, "buffers":["z","out"]}]
        info["cpu_replay"][label] = errors(cpu_replay(a,b,maps,q,k,scales), reference)
    for key in ("x","y","z"):
        plan["buffers"][key] = scratch
    plan["methods"]["dense_mps"] = [{"gemm":[d,d,d,1], "buffers":["a","b","out"]}]
    info["cpu_replay"]["dense_mps"] = errors(a @ b, reference)
    serialized = json.dumps(plan,sort_keys=True).encode()
    (root/"plan.json").write_bytes(serialized)
    info["plan_sha256"] = digest(serialized)
    return info, reference, plan["order"]


def benchmark(args):
    report = {"started_utc":datetime.now(timezone.utc).isoformat(),
              "os":platform.platform(), "numpy":np.__version__,
              "source_sha256":{p.name:digest(p.read_bytes()) for p in
                               (Path(__file__), HERE/"structured_cubes.py", HERE/"order_three_cubature.py",
                                HERE.parent/"check.py", RUNNER)},
              "cycles":args.cycles, "relative_error_limit":TOLERANCE, "cases":[]}
    with TemporaryDirectory() as temp:
        root = Path(temp)
        driver = root/"runner"
        available = not args.cpu_only
        if available:
            subprocess.run([*BUILD, str(RUNNER), "-o", str(driver)], check=True)
            report["build"] = [*BUILD, "../native_runner.mm", "-o", "runner"]
            inventory = subprocess.run(["system_profiler","SPDisplaysDataType","-json"],
                                       capture_output=True, text=True)
            if inventory.returncode == 0:
                report["display_inventory"] = [
                    {k:v for k,v in record.items() if k in
                     ("sppci_model","sppci_cores","spdisplays_metal","_name")}
                    for record in json.loads(inventory.stdout).get("SPDisplaysDataType",[])]
        structured = product(args.outer,args.tiles,(False,True),args.seeds) if args.suite != "dense" else ()
        dense = product((3,),args.tiles,(None,),args.seeds) if args.suite != "structured" else ()
        for outer,tile,upper,seed in chain(structured,dense):
            info, reference, order = make_case(root,outer,tile,upper,seed,args.cycles)
            if available:
                run = subprocess.run([driver], cwd=root, text=True, capture_output=True)
                if run.returncode and "No Metal device" in run.stderr:
                    info["native_error"] = {"exit":run.returncode, "stderr":run.stderr.strip()}
                    report["gpu_status"] = "unavailable: MTLCreateSystemDefaultDevice returned nil"
                    available = False
                elif run.returncode:
                    raise RuntimeError(run.stderr)
                else:
                    raw = json.loads((root/"results.json").read_text())
                    methods = list(info["cpu_replay"])
                    for label in methods:
                        out = np.fromfile(root/(label+".bin"), dtype=np.float32).reshape(reference.shape)
                        info.setdefault("gpu_error",{})[label] = errors(out,reference)
                    info["gpu_raw"] = raw
                    compared = ("tetrahedron","bilr") if upper is None else ("structured",)
                    info["paired"] = paired_stats(raw, methods, compared, order)
                    report["gpu_status"] = "measured"
            report["cases"].append(info)
        if args.cpu_only:
            report["gpu_status"] = "CPU validation requested"
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outer", nargs="+", type=int, choices=(3,4), default=[3,4])
    parser.add_argument("--tiles", nargs="+", type=int, choices=(16,32,64,128,256), default=[64,128])
    parser.add_argument("--seeds", nargs="+", type=int, default=[29511,29513])
    parser.add_argument("--suite", choices=("all","structured","dense"), default="all")
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cycles <= 0 or args.output.exists():
        parser.error("use a positive cycle count and a new output file")
    report = benchmark(args)
    with args.output.open("x") as handle:
        json.dump(report,handle,indent=2,allow_nan=False)
        handle.write("\n")
    print(report["gpu_status"], "| fully CPU-validated",len(report["cases"]),"cases")
