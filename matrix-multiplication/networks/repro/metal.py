"""Run dense or block-masked two-method 10,240 FP32 Metal experiments."""
import argparse
from contextlib import ExitStack, contextmanager
import csv
import ctypes
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import shutil
from statistics import median
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time

ASSETS = Path(__file__).resolve().parent / "metal_assets"
MANIFEST = "86c1a75154cf8c03cc9f2b698bf4b2c1c3ce371a7b7b3e3ecb783686ef50ceda"
N = 10240
SEEDS = (20261222, 20261223, 20261224)
MASKS = ("general", "upper", "tridiagonal")
LIMIT = 2e-4
BUILD = ["clang++", "-std=c++17", "-O2", "-fobjc-arc", "-framework", "Foundation",
         "-framework", "Metal", "-framework", "MetalPerformanceShaders", "native.mm"]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def cases(suite):
    if suite == "pairs":
        return [(seed, None) for seed in SEEDS]
    return [(seed, mask) for seed in SEEDS[:2] for mask in MASKS]


def case_key(seed, mask):
    return f"{mask}-{seed}" if mask else str(seed)


def methods(mask):
    return ("hs2", "structured" if mask else "d2")


def assets():
    """The offline path uses only the Python standard library."""
    payload = (ASSETS/"manifest.json").read_bytes()
    require(sha256(payload).hexdigest() == MANIFEST, "Changed Metal manifest")
    manifest = json.loads(payload)
    for name, expected in manifest["sha256"].items():
        require(sha256((ASSETS/name).read_bytes()).hexdigest() == expected, f"Changed asset {name}")
    for seed, mask in cases("pairs") + cases("masks"):
        key = case_key(seed, mask)
        labels = methods(mask)
        plan = json.loads((ASSETS/f"plan-{key}.json").read_bytes())
        ref = manifest["reference"][key]
        shaders = {s["source"] for m in plan["methods"].values() for s in m if "source" in s}
        require(shaders == set(ref["shaders"]) and all(x in manifest["sha256"]
                for x in ref["shaders"].values()), f"Missing shader for {key}")
        order = plan["order"]
        require(set(plan["methods"]) == set(labels) and plan["warmups"] == 1, "Unexpected methods")
        require(len(order) == 8 and all(tuple(a) in (labels, labels[::-1]) and a == b[::-1]
                for a,b in zip(order[::2], order[1::2])), f"Round pairing failed for {key}")
        sizes = dict(plan["buffers"], a=4*N*N, b=4*N*N)
        require(sum(sizes.values()) == 1993.25 * 2**20, "Unexpected shared allocation")
    return manifest


def launch(root):
    run = subprocess.run([str(root/"driver")], cwd=root, capture_output=True, text=True)
    require(run.returncode == 0, run.stderr.strip() or f"Metal runner exited {run.returncode}")
    return json.loads((root/"results.json").read_bytes())


def probe(root):
    """Test the actual SIMD fragment order before allocating the large matrices."""
    plan = {"buffers":{"a":"a", "b":"b", "out":256}, "warmups":1, "order":[],
            "methods":{"layout":[{"name":"probe", "threads":32, "buffers":["a","out"],
                                  "source":"probe.metal"}]}}
    (root/"plan.json").write_text(json.dumps(plan))
    for name in "ab":
        (root/name).write_bytes(struct.pack("64f", *range(64)))
    info = launch(root)
    mapping = struct.unpack("64f", (root/"layout.bin").read_bytes())
    positions = [(i&17) | ((i&6)<<1) | ((i&8)>>2) for i in range(32)]
    require(list(mapping) == [2*x+j for x in positions for j in range(2)],
            f"Unsupported SIMD fragment layout on {info['device']}")
    return positions


@contextmanager
def monitor():
    """Sample macOS memory pressure outside the native command encoder."""
    read = ctypes.CDLL(None).sysctlbyname
    stop = Event()
    history = []

    def sample():
        level = ctypes.c_int()
        length = ctypes.c_size_t(ctypes.sizeof(level))
        rc = read(b"kern.memorystatus_vm_pressure_level", ctypes.byref(level),
                  ctypes.byref(length), None, 0)
        history.append([time.time(), None if rc else level.value])

    def watch():
        while not stop.wait(0.5):
            sample()

    sample()
    require(history[-1][1] in (None,1), "Elevated memory pressure. Free memory before timing.")
    thread = Thread(target=watch)
    thread.start()
    try:
        yield history
    finally:
        stop.set()
        thread.join()
        sample()


def free_percent():
    tool = shutil.which("memory_pressure")
    if not tool:
        return None
    status = subprocess.run([tool], text=True, capture_output=True)
    match = re.search(r"System-wide memory free percentage: (\d+)%", status.stdout)
    if match:
        available = int(match[1])
        require(available >= 25, f"Only {available}% system memory free. Free memory before timing.")
        return available
    return None


def write_inputs(root, seed, mask=None):
    import numpy as np
    rng = np.random.default_rng(seed)
    hashes = {}
    for name in "ab":
        digest = sha256()
        with (root/name).open("wb") as stream:
            for start in range(0, N, 128):
                panel = rng.standard_normal((128,N), dtype=np.float32)
                if mask:
                    # Draw every entry before zeroing unsupported 1,024-square blocks.
                    k = N // 10
                    i = start // k
                    support = "tridiagonal" if name == "a" else mask
                    for j in range(10):
                        if ((support == "tridiagonal" and abs(i-j) > 1)
                                or (support == "upper" and i > j)):
                            panel[:, j*k:(j+1)*k] = 0
                digest.update(panel)
                panel.tofile(stream)
        hashes[name] = digest.hexdigest()
    return hashes


def verify_outputs(root, warmups, mask=None):
    """Check all entries against a panelled FP64 product, hashing each replay."""
    import numpy as np
    labels = methods(mask)
    for name in ("a","b",*(k+".bin" for k in labels)):
        require((root/name).stat().st_size == 4*N*N, f"Incomplete {name}")
    a,b = [np.memmap(root/name, mode="r", dtype="f4", shape=(N,N)) for name in "ab"]
    total = 0.0
    squares = dict.fromkeys(labels, 0.0)
    worst = dict.fromkeys(labels, 0.0)
    hashes = {k:sha256() for k in labels}
    block = np.empty((256,N), dtype="f4")
    diff = np.empty_like(block, dtype="f8")
    reference = np.empty_like(diff)
    with ExitStack() as stack:
        streams = {k:stack.enter_context((root/(k+".bin")).open("rb")) for k in labels}
        for i in range(0,N,256):
            left = a[i:i+256].astype("f8")
            for j in range(0,N,512):
                reference[:,j:j+512] = left @ b[:,j:j+512].astype("f8")
            np.square(reference, out=diff)
            total += float(np.sum(diff))
            for k in labels:
                require(streams[k].readinto(block) == block.nbytes, f"Short replay for {k}")
                hashes[k].update(block)
                np.subtract(block, reference, out=diff)
                np.abs(diff, out=diff)
                peak = float(np.max(diff))
                require(math.isfinite(peak), f"Nonfinite result for {k}")
                worst[k] = max(worst[k], peak)
                np.square(diff, out=diff)
                squares[k] += float(np.sum(diff))
    require(0 < total < math.inf, "Invalid FP64 reference norm")
    errors = {}
    for k in labels:
        digest = hashes[k].hexdigest()
        require(digest == warmups[k], f"{k} warm-up and replay hashes differ")
        relative = math.sqrt(squares[k]/total)
        require(relative < LIMIT, f"{k} relative error {relative} exceeded {LIMIT}")
        errors[k] = dict(entries=N*N, relative_frobenius=relative, max_abs=worst[k],
                         passed=True, sha256=digest)
    return errors


def run(seed, manifest, mask=None):
    import numpy as np
    key = case_key(seed, mask)
    labels = methods(mask)
    plan_name = f"plan-{key}.json"
    pins = manifest["sha256"]
    prior = manifest["reference"][key]
    with TemporaryDirectory() as tmp, monitor() as vm:
        root = Path(tmp)
        require(shutil.disk_usage(root).free > 4*4*N*N, "Need at least 1,600 MiB of temporary space")
        free_percent()
        for name in ("native.mm", "probe.metal"):
            shutil.copyfile(ASSETS/name, root/name)
        for name, asset in prior["shaders"].items():
            shutil.copyfile(ASSETS/asset, root/name)
        subprocess.run(BUILD + ["-o","driver"], cwd=root, check=True)
        positions = probe(root)
        inputs = write_inputs(root, seed, mask)
        shutil.copyfile(ASSETS/plan_name, root/"plan.json")
        plan = json.loads((root/"plan.json").read_bytes())
        free = free_percent()
        print(f"Seed {seed}   {mask or 'dense'}   8 paired rounds, 1,993.25 MiB of Metal buffers", flush=True)
        start = datetime.now(timezone.utc).isoformat()
        result = launch(root)
        end = datetime.now(timezone.utc).isoformat()
        require(result.pop("methods") == plan["methods"] and result["order"] == plan["order"],
                "Executed a different Metal plan")
        require(result["buffer_bytes"] == dict(plan["buffers"], a=4*N*N, b=4*N*N),
                "Incorrect Metal buffer sizes")
        require(result["warmups"] == 1 and result["warmup_order"] == sorted(labels)
                and not result["metal_fast_math"] and not result["mps_allow_reduced_precision"],
                "Unexpected warm-up or precision settings")
        for field in ("samples_ms","submit_ms"):
            require(set(result[field]) == set(labels), f"Unexpected methods for {field}")
            for values in result[field].values():
                require(len(values) == 8 and all(math.isfinite(x) and x > 0 for x in values),
                        f"Invalid {field} samples")
        errors = verify_outputs(root, result["warmup_hashes"], mask)
    result.update(n=N, labels=labels, seed=seed, cohort=mask or "confirmation", start=start, end=end,
                  inputs=inputs, errors=errors, limit=LIMIT, pair_positions=positions,
                  build=BUILD, numpy=np.__version__, vm_samples=vm, free_pct_before=free,
                  plan_sha256=pins[plan_name], driver_sha256=pins["native.mm"],
                  shaders={name:pins[asset] for name,asset in prior["shaders"].items()},
                  stats=prior["stats"],
                  runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  archive_receipt_sha256=prior["receipt_sha256"],
                  archive_inputs_match=inputs == prior["inputs"],
                  archive_outputs_match=result["warmup_hashes"] == prior["outputs"])
    return result


def summarize(records):
    cohort = records[0]["cohort"]
    require(all(r["cohort"] == cohort for r in records), "Cannot pool distinct input masks")
    mask = None if cohort == "confirmation" else cohort
    labels = methods(mask)
    candidate = labels[1]
    row = dict(mask=mask) if mask else {}
    row.update(seed=records[0]["seed"] if len(records) == 1 else "pooled", rounds=8*len(records))
    for field,clock in (("samples_ms","gpu"),("submit_ms","wall")):
        pairs = [(x,y) for d in records for x,y in zip(d[field][candidate],d[field]["hs2"])]
        row[f"{clock}_{candidate}_ms"] = round(median(x for x,y in pairs),6)
        row[clock+"_hs2_ms"] = round(median(y for x,y in pairs),6)
        row[clock+"_saved_pct"] = round(100*median(1-x/y for x,y in pairs),6)
        row[clock+"_wins"] = sum(x<y for x,y in pairs)
    for k in labels:
        row[k+"_max_relative_error"] = max(d["errors"][k]["relative_frobenius"] for d in records)
    row["peak_vm_level"] = max((v for d in records for _,v in d["vm_samples"] if v is not None), default=None)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="new or empty output directory")
    action.add_argument("--check-plan", action="store_true", help="check original assets without a GPU")
    parser.add_argument("--suite", choices=("pairs", "masks"), default="pairs",
                        help="dense D2/HS2 (default) or three structured/HS2 comparisons")
    parser.add_argument("--seed", type=int, choices=SEEDS,
                        help="select one seed (20261224 is available only for dense pairs)")
    args = parser.parse_args()
    selected = [(s,m) for s,m in cases(args.suite) if args.seed in (None,s)]
    if not selected:
        parser.error("the masks suite uses only seeds 20261222 and 20261223")
    manifest = assets()
    if args.check_plan:
        print("Verified 3 dense and 6 masked 10,240 Metal plans, shaders, layout probe and native driver.")
        return
    if sys.platform != "darwin" or not shutil.which("clang++"):
        parser.error("Metal timing requires macOS with the Xcode command-line tools")
    try:
        import numpy
    except ImportError:
        parser.error("Metal timing needs NumPy installed in this Python environment")
    root = args.output
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        parser.error("choose a new or empty output directory")
    root.mkdir(parents=True, exist_ok=True)
    results = []
    for seed, mask in selected:
        record = run(seed, manifest, mask)
        filename = (f"m5-{N}-{mask}-{seed}.json" if mask else f"confirmation-{N}-{seed}.json")
        with (root/filename).open("x") as handle:
            json.dump(record,handle,sort_keys=True,indent=2,allow_nan=False)
            handle.write("\n")
        results.append(record)
        if not record["archive_inputs_match"]:
            print("Warning: this NumPy stream differs from the archived input bytes.", file=sys.stderr)
        if not record["archive_outputs_match"]:
            print("Warning: outputs differ from the archive. Local replay and FP64 checks passed.",
                  file=sys.stderr)
    rows = []
    for cohort in dict.fromkeys(d["cohort"] for d in results):
        records = [d for d in results if d["cohort"] == cohort]
        rows.extend(summarize([d]) for d in records)
        if len(records) > 1:
            rows.append(summarize(records))
    with (root/"summary.csv").open("x",newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{results[0]['device']}   10,240 FP32   Full FP64 and warm-up/replay hash checks passed")
    masked = args.suite == "masks"
    candidate = "structured" if masked else "d2"
    label = "Packed" if masked else "D2"
    print(("Right mask    " if masked else "") +
          f"Seed       {label:>6} GPU ms  HS2 GPU ms  GPU saved  GPU wins  Wall saved")
    for row in rows:
        print((f"{row['mask']:14}" if masked else "") +
              f"{row['seed']!s:10} {row[f'gpu_{candidate}_ms']:13.2f} {row['gpu_hs2_ms']:11.2f}"
              f" {row['gpu_saved_pct']:+8.2f}%   {row['gpu_wins']:2}/{row['rounds']:<2}"
              f"     {row['wall_saved_pct']:+7.2f}%")
    print(f"Results in {root}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Metal run failed: {exc}")
