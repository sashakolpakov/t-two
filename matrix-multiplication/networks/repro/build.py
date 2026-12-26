"""Build the self-contained experiment and verification zipapp from t-two."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
NET = HERE.parent
MM = NET.parent
sys.path.insert(0, str(NET))
import live_cuda
from bridge import bundle as selected

# Only benchmark sources and records used by the standalone checks.
MODULES = """
check centered paired_six shortened sparse_grid projected_grid weighted_sections
cycle_eight cycle_shift cycle_projection cycle_alias cycle_prune partial_lanes
cycle_weights cycle_bound
"""
NETWORKS = """
live_cuda timing d2_pairs_cuda dense_pairs_cuda masked_pairs_cuda hexagon_masks
hexagon_masks_cuda structured_cuda structured_metal structured_cubes order_three_cubature
weighted_bound heavy gauge_search pair_report cuda_crossover
repeat-hs2/stages_cuda repeat-hs2/warmup_cuda
"""
RECORDS = """
weighted-bound.json paired-products.csv cuda-replay/*.json
repro/runs/m5/*.json repro/runs/a6000/*.json
repro/runs/package.csv repro/runs/latest-hs2.csv
repro/runs/m5-masks/*.json repro/runs/m5-masks/summary.csv
repro/runs/metal-check/*.json repro/runs/metal-check/summary.csv
repro/runs/metal-final/*.json repro/runs/metal-final/summary.csv
repro/runs/confirm-ssh/confirm-32768.json repro/runs/confirm-ssh/confirm*.csv
repro/runs/tiled/tiled-events.json
repro/runs/tiled/tables/tiled-pairs.csv repro/runs/tiled/tables/tiled-stages.csv
repeat-hs2/**/*.json repeat-hs2/*.csv hexagon-replay/confirmation-10240-*.json
hexagon-masks/m5-*.json masked-pairs-cuda/*-hs2.json d2-pairs-*-a6000.json
"""


def bundle():
    source = live_cuda.export_checkout()
    live_cuda.verify_sources(source)
    files = {("plans/" if key.split("/")[0].isdigit() else "") + key: data
             for key, data in source.items() if key != "__main__.py"}
    for name in MODULES.split():
        files[name+".py"] = (MM/(name+".py")).read_bytes()
    for pattern in [name+".py" for name in NETWORKS.split()] + RECORDS.split():
        paths = sorted(NET.glob(pattern))
        if not paths:
            raise FileNotFoundError(pattern)
        for path in paths:
            files[path.relative_to(MM).as_posix()] = path.read_bytes()
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        subprocess.run([sys.executable, "-B", HERE/"metal_assets/export.py", folder], check=True)
        for path in (Path(folder)/"metal_assets").iterdir():
            files["metal_assets/"+path.name] = path.read_bytes()
    for name in ["counts.py", "cuda.py", "metal.py", "audit.py", "README.md"]:
        files[name] = (HERE/name).read_bytes()
    # Bind the main package to the exact distributed weighted-grid runner.
    inner = selected.TARGET.read_bytes()
    if inner != selected.archive():
        raise SystemExit("Rebuild bridge/selected-grids.pyz with bridge/bundle.py --write")
    files["selected-grids.pyz"] = inner
    files["__main__.py"] = (HERE/"launcher.py").read_bytes()
    digests = {name: sha256(data).hexdigest() for name, data in files.items()}
    files["manifest.json"] = json.dumps(digests, sort_keys=True, indent=2).encode()
    return live_cuda.pack(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=NET/"t-two-repro.pyz")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="compare bytes and verify the published tables")
    action.add_argument("--force", action="store_true", help="replace a previous build")
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    tempfile.tempdir = str(HERE)
    blob = bundle()
    checksum = args.output.with_suffix(args.output.suffix+".sha256")
    line = f"{sha256(blob).hexdigest()}  {args.output.name}\n"
    if args.check:
        if args.output.read_bytes() != blob:
            raise SystemExit("Archive differs from fresh build")
        if args.output.resolve()==(NET/"t-two-repro.pyz") and checksum.read_text(encoding="ascii") != line:
            raise SystemExit("Published checksum differs from fresh build")
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            tables = Path(folder)/"tables"
            subprocess.run([sys.executable, "-B", "-S", args.output.resolve(), "verify",
                            "--output", tables], cwd=folder, check=True)
            for source in (HERE/"counts.csv", HERE/"runs/package.csv", HERE/"runs/latest-hs2.csv"):
                if source.read_bytes() != (tables/source.name).read_bytes():
                    raise SystemExit(f"Regenerated table differs from {source}")
            if (tables/"selected-grids.pyz").read_bytes() != selected.TARGET.read_bytes():
                raise SystemExit("Embedded selected-grid runner differs from standalone copy")
            records = [*(selected.GRID/"traffic").glob("*.csv"),
                       selected.GRID/"leaf10"/"prefix.csv", selected.GRID/"leaf10"/"prefix-stages.csv",
                       selected.GRID/"leaf10"/"prefix-16384.json",
                       selected.GRID/"leaf10"/"prefix-20480.json",
                       *(selected.GRID/"leaf10").glob("confirm*.csv"),
                       *(selected.GRID/"leaf10").glob("confirm-*.json")]
            for source in records:
                if source.read_bytes() != (tables/"selected"/source.name).read_bytes():
                    raise SystemExit(f"Export differs from {source}")
            for name in ("metal-check","metal-final"):
                if (HERE/"runs"/name/"summary.csv").read_bytes() != (tables/(name+".csv")).read_bytes():
                    raise SystemExit(f"Regenerated table differs from {name}")
            for source in (HERE/"runs/confirm-ssh").glob("confirm*"):
                if (tables/"confirm-ssh"/source.name).read_bytes() != source.read_bytes():
                    raise SystemExit(f"SSH confirmation differs from {source}")
            repeat = HERE/"runs/tiled"
            expected = [repeat/"tiled-events.json", repeat/"tables/tiled-pairs.csv",
                        repeat/"tables/tiled-stages.csv"]
            exported = tables/"selected-ssh"
            if {p.name for p in exported.iterdir()} != {p.name for p in expected}:
                raise SystemExit("Unexpected SSH repeat exports")
            for source in expected:
                if source.read_bytes() != (exported/source.name).read_bytes():
                    raise SystemExit(f"SSH repeat export differs from {source}")
    elif args.force:
        with tempfile.TemporaryDirectory(dir=args.output.parent) as folder:
            path = Path(folder)/"build.pyz"
            live_cuda.publish(path, blob, executable=True)
            os.replace(path, args.output)
    else:
        live_cuda.publish(args.output, blob, executable=True)
    if not args.check and args.output.resolve()==(NET/"t-two-repro.pyz"):
        checksum.write_text(line, encoding="ascii")
    print(sha256(blob).hexdigest(), args.output)


if __name__ == "__main__":
    main()
