"""Replay frozen order-10,240 D2/HS2 alongside direct MPS on a shared Metal queue.

--check-plan verifies the original plans, sources and Gaussian input stream
without writing matrix files or timing the CPU. A live run needs macOS, the
Metal compiler, a compatible SIMD layout, and space for the runner's temporary
inputs and deferred output replays. The three supported seeds are the archived
confirmation inputs. Six permutations per seed balance method position and
within-round neighbors. Results describe this device and these inputs.
"""
import argparse
import ctypes
from hashlib import sha256
from itertools import permutations
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import median
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import confirmation_trials as frozen
import deferred_trials as engine

LABELS = (*frozen.LABELS, "mps")
N = frozen.N


def digest(data):
    return sha256(data).hexdigest()


def plan_digest(plan):
    return digest(json.dumps(plan, sort_keys=True).encode())


def all_orders(seed):
    rows = [list(row) for row in permutations(LABELS)]
    Random(seed).shuffle(rows)
    return rows


def pinned_plan(seed):
    record_path = frozen.ROOT / f"confirmation-{N}-{seed}.json"
    archived = json.loads(record_path.read_text())
    frozen.validate(archived, seed)
    plan, shaders, stats, blocks = frozen.specification(N, "confirmation", seed)
    original_hash = plan_digest(plan)
    shader_hashes = {name: digest(text.encode()) for name, text in shaders.items()}
    driver_hash = digest(engine.dv.driver_source().encode())
    if (original_hash != archived["plan_sha256"] or stats != archived["stats"]
            or shader_hashes != archived["shaders"] or driver_hash != archived["driver_sha256"]):
        raise ValueError(f"Frozen specification differs from confirmation record {seed}")
    plan["methods"]["mps"] = [{"gemm": [N, N, N, 1], "buffers": ["a", "b", "out"]}]
    plan["order"] = all_orders(seed)
    stats["mps"] = {"products": N**3, "total": (2*N-1)*N*N, "batch": 1, "leaf": N}
    audit = {"seed": seed, "original_plan_sha256": original_hash, "plan_sha256": plan_digest(plan),
             "shader_sha256": shader_hashes, "driver_sha256": driver_hash,
             "archive_sha256": digest(record_path.read_bytes()), "input_sha256": archived["inputs"],
             "order": plan["order"], "buffer_bytes": archived["buffer_bytes"],
             "warmups_per_method": plan["warmups"]}
    return (plan, shaders, stats, blocks), audit


def check_inputs(seed, expected):
    hashes = {key: sha256() for key in ("a", "b")}
    for key, panel in frozen.ct.panels(N, seed, False):
        hashes[key].update(panel)
    if {key: h.hexdigest() for key,h in hashes.items()} != expected:
        raise ValueError(f"Gaussian FP32 panels differ from confirmation record {seed}")


def metal_status():
    if sys.platform != "darwin":
        return "Metal requires macOS."
    library = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    create = library.MTLCreateSystemDefaultDevice
    create.argtypes = []
    create.restype = ctypes.c_void_p
    return None if create() else "MTLCreateSystemDefaultDevice returned nil."


def paired(records):
    """Summarize the ratios of matching rounds, preserving seed boundaries."""
    summary = {}
    for metric, key in (("gpu", "samples_ms"), ("wall", "submit_ms")):
        summary[metric] = {}
        for control in ("hs2", "mps"):
            ratios = []
            for d in records:
                if d["order"] != all_orders(d["seed"]):
                    raise ValueError("Recorded round order differs from the plan")
                candidate, baseline = (d[key][k] for k in ("d2", control))
                if len(candidate) != len(d["order"]) or len(baseline) != len(d["order"]):
                    raise ValueError("Incomplete round")
                for x,y in zip(candidate, baseline, strict=True):
                    if not all(isfinite(v) and v > 0 for v in (x,y)):
                        raise ValueError("Invalid timing sample")
                    ratios.append(x/y)
            summary[metric][control] = {"median_d2_over_control": median(ratios),
                                        "median_saving_pct": 100*median(1-r for r in ratios),
                                        "wins": sum(r < 1 for r in ratios), "rounds": len(ratios)}
    return summary


def live(seed, spec, audit):
    # Reuse the original pressure monitor, device layout probe, deferred writer,
    # per-method warmup hash, post-timing replay, and full panelled FP64 verifier.
    ct = frozen.ct
    compact = engine.bt.compact
    def source_pins():
        return frozen.pins() | {"networks/live_metal.py": digest(Path(__file__).read_bytes())}

    def specification(n, cohort, selected_seed):
        if (n, cohort, selected_seed) != (N, "live", seed):
            raise ValueError("Unexpected request for a frozen specification")
        return spec

    with (patch.multiple(compact, specification=specification, pins=source_pins),
          patch.object(ct, "COHORTS", {"live": LABELS}),
          patch.multiple(ct.cn, compile_driver=engine.dv.compile_driver,
                         driver_source=engine.dv.driver_source),
          patch.object(ct.rd, "verify", engine.verify),
          patch.object(ct.rd.tb, "pressure", engine.bt.fc.pt.ready)):
        record = compact.observed(N, "live", seed, False)
    if (record["inputs"] != audit["input_sha256"] or record["plan_sha256"] != audit["plan_sha256"]
            or record["shaders"] != audit["shader_sha256"] or record["driver_sha256"] != audit["driver_sha256"]
            or record["buffer_bytes"] != audit["buffer_bytes"] or record["warmup_order"] != sorted(LABELS)):
        raise ValueError("Execution did not match checked specification")
    for label in LABELS:
        error = record["errors"][label]
        if (not error["passed"] or error["entries"] != N*N
                or record["warmup_hashes"][label] != error["sha256"]):
            raise ArithmeticError(f"Full FP64 or replay verification failed for {label}, seed {seed}")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=frozen.SEEDS, default=frozen.SEEDS)
    parser.add_argument("--check-plan", action="store_true", help="check archive and input hashes only")
    parser.add_argument("--output", type=Path, help="new JSON result path (required for live runs)")
    args = parser.parse_args()
    if not __debug__:
        parser.error("the confirmation runner requires enabled assertions")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("duplicate seeds")
    if args.output is None and not args.check_plan:
        parser.error("supply --output for a live run")
    if args.output is not None and args.output.exists():
        parser.error("output already exists")

    report = {"n": N, "methods": LABELS, "plans": [], "measurements": []}
    unavailable = None if args.check_plan else metal_status()
    for seed in args.seeds:
        spec, audit = pinned_plan(seed)
        report["plans"].append(audit)
        if args.check_plan:
            check_inputs(seed, audit["input_sha256"])
        elif unavailable is None:
            record = live(seed, spec, audit)
            record["paired"] = paired([record])
            report["measurements"].append(record)

    if args.check_plan:
        report["status"] = "plans, frozen sources and streamed input digests verified; no timings"
    elif unavailable:
        report["status"] = "Metal unavailable"
        report["reason"] = unavailable
    else:
        report["status"] = "measured"
        report["paired_all_rounds"] = paired(report["measurements"])
    if args.output:
        with args.output.open("x") as handle:
            json.dump(report, handle, allow_nan=False, indent=2)
            handle.write("\n")
        print(report["status"], report.get("reason", ""))
    else:
        print(json.dumps(report, indent=2))
    return 2 if unavailable else 0


if __name__ == "__main__":
    raise SystemExit(main())
