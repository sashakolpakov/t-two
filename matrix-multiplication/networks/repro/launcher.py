"""Verify the archived results or run fresh FP32 experiments locally or via SSH."""
import argparse
import csv
from hashlib import sha256
import io
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys
import tempfile
from zipfile import ZipFile

GRID_ORDERS = {"prefix": (16384, 20480), "confirm": (16384, 20480, 32768)}

# Keep benchmark stdout on the SSH diagnostic channel. Only result files travel
# back on stdout. The caller does not need a checkout or scp on either side.
BOOTSTRAP = """
from pathlib import Path
import subprocess, sys, tempfile, zipfile, io
with tempfile.TemporaryDirectory(prefix='.t-two-',dir='.') as temp:
    work = Path(temp).resolve()
    app = work / 'job.pyz'
    app.write_bytes(sys.stdin.buffer.read())
    out = work / 'results'
    args = [sys.executable, '-B', str(app), *sys.argv[2:]]
    if sys.argv[1] == "save":
        args.extend(["--output", str(out)])
    status = subprocess.call(args, cwd=work, stdout=sys.stderr)
    if status:
        sys.exit(status)
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.rglob('*')):
            if path.is_file():
                z.write(path, path.relative_to(out))
    sys.stdout.buffer.write(payload.getvalue())
"""


def unpack(archive, folder, check=False):
    with ZipFile(archive) as z:
        names = z.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Duplicate archive member")
        for name in names:
            path = PurePosixPath(name)
            if not path.parts or path.is_absolute() or ".." in path.parts or str(path) != name:
                raise ValueError(f"Invalid relative path {name}")
        if check:
            manifest = json.loads(z.read("manifest.json"))
            if set(names) != set(manifest) | {"manifest.json"}:
                raise ValueError("Incomplete archive")
            for name, digest in manifest.items():
                if sha256(z.read(name)).hexdigest() != digest:
                    raise ValueError(f"Changed file {name}")
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=check)
            z.extractall(folder)


def remote(app, args, flags):
    if args.ssh.startswith("-") or not args.ssh.strip():
        raise ValueError("Expected [user@]host")
    command = "cd " + shlex.quote(args.remote_dir) + " && "
    if args.env_file:
        command += ". " + shlex.quote(args.env_file) + " >&2 && "
    save = args.output and not args.dry_run
    command += "exec " + shlex.join([args.python, "-B", "-c", BOOTSTRAP,
                                     "save" if save else "console", args.mode, *flags])
    result = subprocess.run(["ssh", "-T", args.ssh, command], input=app.read_bytes(),
                            stdout=subprocess.PIPE, check=True)
    if save:
        unpack(io.BytesIO(result.stdout), args.output)
        print("Retrieved", args.output)


def verify_ssh_repeat(root, run, output):
    """Audit the separate SSH session against the original tiled cycle."""
    source = root/"networks/repro/runs/tiled"
    events = source/"tiled-events.json"
    checked = root/"checked-ssh"
    run("-S", "selected-grids.pyz", "--check", "tiled", "--events", str(events),
        "--output", str(checked), capture=True)
    with ZipFile(root/"selected-grids.pyz") as archive:
        original = json.loads(archive.read("networks/bridge/grid/traffic/tiled-events.json"))
    repeat = json.loads(events.read_bytes())

    def same(old, new, fields):
        for field in fields:
            if old[field] != new[field]:
                raise ValueError(f"SSH repeat differs from original tiled run in {field}")

    same(original, repeat, ("choice", "counts", "source_sha256", "device", "card", "driver",
                            "runtime", "cupy", "numpy", "tf32", "profile"))
    if not original["end"] < repeat["start"]:
        raise ValueError("SSH repeat must follow the original tiled run")
    for old, new in zip(original["cases"], repeat["cases"], strict=True):
        same(old, new, ("seed", "inputs", "entries", "plan", "projection", "norm"))
        for control, pair in old["pairs"].items():
            other = new["pairs"][control]
            same(pair, other, ("order", "warmups", "errors", "replay"))
            if any(pair[clock] == other[clock] for clock in ("gpu_ms", "wall_ms")):
                raise ValueError(f"SSH repeat reuses original {control} timings")

    files = {events.name: events.read_bytes()}
    for name in ("tiled-pairs.csv", "tiled-stages.csv"):
        files[name] = (checked/name).read_bytes()
        if files[name] != (source/"tables"/name).read_bytes():
            raise ValueError(f"SSH repeat disagrees with {name}")
    if output:
        folder = output/"selected-ssh"
        folder.mkdir()
        for name, data in files.items():
            (folder/name).write_bytes(data)
    print("Verified the separate SSH tiled-cycle repeat against all three controls.")


def verify_confirmation_repeat(root, run, output):
    """Replay the later three-input SSH evidence separately from the 72 primary pairs."""
    source = root/"networks/repro/runs/confirm-ssh"
    run("-S", "selected-grids.pyz", "--check", "confirm", "--orders", "32768",
        "--results", source, capture=True)
    with ZipFile(root/"selected-grids.pyz") as archive:
        first = json.loads(archive.read("networks/bridge/grid/leaf10/confirm-32768.json"))
    later = json.loads((source/"confirm-32768.json").read_bytes())
    if not first["end"] < later["start"]:
        raise ValueError("SSH check must follow the three-seed cycle comparison")
    for key in ("device", "card", "numpy", "cupy", "runtime", "driver"):
        if first[key] != later[key]:
            raise ValueError(f"SSH confirmation platform differs in {key}")
    for before, after in zip(first["cases"], later["cases"], strict=True):
        for control, a in before["pairs"].items():
            b = after["pairs"][control]
            if a["errors"] != b["errors"] or any(a[k] == b[k] for k in ("gpu_ms", "wall_ms")):
                raise ValueError(f"SSH confirmation mismatch or reused timings for {control}")
    if output:
        target = output/"confirm-ssh"
        target.mkdir()
        for record in source.iterdir():
            (target/record.name).write_bytes(record.read_bytes())
    print("Verified the 24 later SSH rounds against the three-input cycle.")


def local(app, args, flags):
    with tempfile.TemporaryDirectory(prefix=".t-two-", dir=".") as tmp:
        root = Path(tmp).resolve()
        unpack(app, root, check=True)
        env = dict(os.environ, TMPDIR=str(root), CUPY_CACHE_DIR=str(root/"cupy"),
                   CUDA_CACHE_PATH=str(root/"cuda-cache"), PYTHONDONTWRITEBYTECODE="1",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
                   NVIDIA_TF32_OVERRIDE="0", CUPY_TF32="0")
        def run(*parts, capture=False):
            return subprocess.run([sys.executable, "-B", *parts], cwd=root, env=env,
                                  stdout=subprocess.PIPE if capture else None, check=True).stdout

        output = args.output.resolve() if args.output else root/"results"
        if args.mode == "inputs":
            run("selected-grids.pyz", "--inputs")
            return
        if args.mode == "cuda" and args.suite in ("projection", "tiled", *GRID_ORDERS):
            orders = args.orders or GRID_ORDERS.get(args.suite, ())
            if args.dry_run:
                run("-S", "selected-grids.pyz")
                if args.suite == "confirm":
                    print("Confirmation at orders", ", ".join(map(str, orders)) + ".",
                          "Three fresh seeds per order, paired separately with fused Strassen "
                          "and direct multiplication.")
                elif args.suite == "prefix":
                    print("Dense W32 prefix tiles at orders", ", ".join(map(str, orders)),
                          "against fused Strassen at depth 11 with two fixed seeds.")
                else:
                    shared = 70848 if args.suite == "tiled" else 65664
                    print(f"{args.suite}: order 32768, block side 2048, 48 GiB GPU, "
                          f"{shared} dynamic shared bytes per block, two seeds, three controls.")
            else:
                subset = ["--orders", *map(str, orders)] if orders else []
                run("selected-grids.pyz", "--run", args.suite, "--card", str(args.gpu or 0),
                    *subset, "--output", str(output))
            return
        if args.mode != "verify":
            run(args.mode+".py", "--output", str(output), *flags)
            return
        run("-S", "metal.py", "--check-plan")
        counts = run("-S", "counts.py", capture=True)
        proof = run("-S", "networks/weighted_bound.py", capture=True)
        if json.loads(proof) != json.loads((root/"networks/weighted-bound.json").read_bytes()):
            raise ValueError("Weighted bound disagrees with the certificate")
        print("Verified the uniform 24.73% bound. Full CUDA circuit counts follow.")
        print("   Order      D2 operations      HS2 operations   Saved")
        for row in csv.DictReader(io.StringIO(counts.decode())):
            print(f"{int(row['order']):8,} {int(row['d2_total_ops']):18,} "
                  f"{int(row['hs2_total_ops']):19,} {float(row['total_ops_saved_pct']):6.2f}%",
                  flush=True)
        run("-S", "audit.py", *(["--output", str(output)] if args.output else []))
        if args.output:
            (output/"counts.csv").write_bytes(counts)
            (output/"weighted-bound.json").write_bytes(proof)
        export = ["--output", str(output/"selected")] if args.output else []
        run("-S", "selected-grids.pyz", *export)
        verify_ssh_repeat(root, run, output if args.output else None)
        verify_confirmation_repeat(root, run, output if args.output else None)
        if args.output:
            # Preserve the independently runnable archive for counter collection
            # and verification of subsequent event files, even over SSH.
            (output/"selected-grids.pyz").write_bytes((root/"selected-grids.pyz").read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=["verify", "inputs", "metal", "cuda"], nargs="?", default="verify",
                        help="verify needs Python 3.11+ only, inputs regenerates all confirmation streams with NumPy")
    parser.add_argument("--output", type=Path, help="new local directory, required for live runs")
    parser.add_argument("--ssh", help="execute on [user@]host and retrieve results")
    parser.add_argument("--remote-dir", default=".", help="existing writable directory on SSH host")
    parser.add_argument("--python", default="python3", help="Python executable on SSH host")
    parser.add_argument("--env-file", help="trusted environment script to source on SSH host after cd")
    parser.add_argument("--seed", type=int, help="run a single input seed on the GPU")
    parser.add_argument("--suite", choices=["pairs", "sweep", "masks", "warmup", "stages",
                                            "projection", "tiled", *GRID_ORDERS],
                        help="Metal and CUDA support pairs (default) and masks. "
                             "CUDA also supports sweep, warmup, stages, the weighted cycle "
                             "(projection or tiled), dense prefix tiles (prefix) and confirm. "
                             "Confirm uses three fresh seeds per order, paired separately with "
                             "fused Strassen and direct multiplication.")
    group = parser.add_argument_group("CUDA options")
    group.add_argument("--orders", nargs="+", type=int,
                       help="default all suite orders (prefix 16384 20480, confirm 16384 20480 32768)")
    group.add_argument("--gpu", type=int, help="physical GPU index, default 0 for weighted grids, first visible otherwise")
    group.add_argument("--dry-run", action="store_true", help="check CUDA plans without hardware")
    args = parser.parse_args()
    if sys.version_info < (3, 11) or not __debug__:
        parser.error("use Python 3.11+ with assertions enabled")
    if args.mode == "inputs" and args.output:
        parser.error("inputs checks digests without writing files")
    if args.mode not in ("verify", "inputs") and not (args.output or args.dry_run):
        parser.error("specify --output with a new local directory")
    if args.output and (args.output.exists() or args.output.is_symlink()):
        parser.error("output path already exists")
    if not args.ssh and (args.remote_dir != "." or args.python != "python3" or args.env_file):
        parser.error("remote options require --ssh")
    if args.mode == "metal" and args.suite not in (None, "pairs", "masks"):
        parser.error("use --suite pairs or --suite masks on Metal")
    if args.suite in ("projection", "tiled") and (args.seed is not None or args.orders):
        parser.error("Weighted cycles use two fixed seeds at order 32768")
    if args.suite in GRID_ORDERS:
        allowed = GRID_ORDERS[args.suite]
        if args.seed is not None:
            parser.error(f"{args.suite} uses fixed seeds")
        if args.orders and (len(args.orders) != len(set(args.orders))
                            or not set(args.orders).issubset(allowed)):
            parser.error(f"Choose distinct {args.suite} orders from {allowed}")
    if args.gpu is not None and args.gpu < 0:
        parser.error("Choose a nonnegative GPU index")
    flags = []
    for name in ("suite", "gpu", "orders", "dry_run", "seed"):
        value = getattr(args, name)
        if value is None or value is False:
            continue
        if args.mode in ("verify", "inputs") or (args.mode == "metal" and name not in ("seed", "suite")):
            parser.error(f"invalid {args.mode} option {name}")
        flags.append("--"+name.replace("_", "-"))
        if value is not True:
            flags.extend(str(v) for v in (value if isinstance(value, list) else [value]))
    (remote if args.ssh else local)(Path(sys.argv[0]).resolve(), args, flags)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
