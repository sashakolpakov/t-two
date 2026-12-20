"""CPU complex64 GEMM cross-check on the archived vendor benchmark inputs.

Run python3 -B accelerate_bench.py --output accelerate-results.json.
Only the native cblas_cgemm calls contribute to the wall samples.
"""
from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

import stream_gemm as sg


HERE = Path(__file__).resolve().parent
SIZES = (2048, 3072, 4096)
WARMUPS, ROUNDS = 1, 8
SOURCES = ("accelerate_bench.py", "accelerate_gemm.c", "stream_gemm.py")
BUILD = ["clang", "-O3", "-std=c11", "-DACCELERATE_NEW_LAPACK",
         "accelerate_gemm.c", "-framework", "Accelerate"]
UNSET = ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def pressure():
    level = int(subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]))
    if level != 1:
        raise RuntimeError(f"memory pressure level {level}, expected 1")
    return level


def run(driver, n, env, vendor_hash):
    seed = 241220 + n
    vendor = HERE / f"vendor-{n}.json"
    reference = json.loads(vendor.read_bytes())
    if reference["n"] != n or reference["seed"] != seed:
        raise ValueError(f"{vendor.name} has a different order or seed")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        pressure()
        sg.operands(root, n, seed)
        inputs = {name: sg.digest(root / name) for name in ("a", "b")}
        if any(value != reference["inputs"][name] for name, value in inputs.items()):
            raise ValueError(f"operand mismatch with {vendor.name}")
        level = pressure()
        start = datetime.now(timezone.utc).isoformat()
        subprocess.run([str(driver), str(n), str(WARMUPS), str(ROUNDS)],
                       cwd=root, env=env, check=True)
        end = datetime.now(timezone.utc).isoformat()
        data = json.loads((root / "accelerate.json").read_bytes())
        expected = dict(n=n, dimensions=[n, n, n], api="cblas_cgemm", device="CPU",
                        dtype="complex64", layout="row-major", warmups=WARMUPS,
                        rounds=ROUNDS, clock="clock_gettime(CLOCK_MONOTONIC)")
        if any(data[key] != value for key, value in expected.items()):
            raise ValueError("unexpected Accelerate configuration")
        samples = data["samples_ms"]
        if len(samples) != ROUNDS or any(not math.isfinite(x) or x <= 0 for x in samples):
            raise ValueError("invalid wall samples")
        pressure()
        errors = sg.verify(root, n, ["accelerate"])
        if inputs != {name: sg.digest(root / name) for name in inputs}:
            raise ValueError("operands changed during measurement")
        data.update(start=start, end=end, seed=seed, inputs=inputs, vendor=vendor.name,
                    vendor_sha256=vendor_hash, memory_pressure_before_call=level,
                    median_ms=median(samples), errors=errors, limit=sg.LIMIT)
        print(n, "CPU median ms", data["median_ms"], "relative Frobenius",
              errors["accelerate"]["relative_frobenius"], flush=True)
        return data


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or args.output.exists():
        parser.error("enable assertions and use a fresh output path")
    sources = {name: sg.digest(HERE / name) for name in SOURCES}
    vendors = {n: sg.digest(HERE / f"vendor-{n}.json") for n in SIZES}
    env = os.environ.copy()
    for key in UNSET:
        env.pop(key, None)
    pressure()
    with TemporaryDirectory() as tmp:
        driver = Path(tmp).resolve() / "accelerate_gemm"
        source = driver.with_suffix(".c")
        source.write_bytes((HERE / source.name).read_bytes())
        if sg.digest(source) != sources[source.name]:
            raise RuntimeError("native source changed before compilation")
        subprocess.run(BUILD + ["-o", driver.name], cwd=driver.parent, check=True)
        results = [run(driver, n, env, vendors[n]) for n in SIZES]
    if (sources != {name: sg.digest(HERE / name) for name in SOURCES} or
            vendors != {n: sg.digest(HERE / f"vendor-{n}.json") for n in SIZES}):
        raise RuntimeError("sources or vendor records changed during measurement")
    report = dict(scope="CPU Cartesian complex64 GEMM, native wall time per call",
                  accuracy_output="first warmup with both components initialized to NaN",
                  cpu=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                              text=True).strip(),
                  numpy=sg.np.__version__, sources=sources, build=BUILD,
                  child_env_unset=UNSET, results=results)
    with args.output.open("x") as out:
        json.dump(report, out, allow_nan=False, sort_keys=True, indent=2)
        out.write("\n")
    if not all(r["errors"]["accelerate"]["passed"] for r in results):
        raise ArithmeticError("CPU accuracy threshold failed, diagnostics saved")


if __name__ == "__main__":
    main()
