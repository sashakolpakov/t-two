"""Build-time only. Export frozen two-method Metal assets to a staging root."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[2:4]]
import confirmation_trials as trial
import cycle_native
import deferred_validation
import hexagon_masks_metal as masks


def digest(data):
    return sha256(data).hexdigest()


def cases():
    for seed in trial.SEEDS:
        receipt = trial.ROOT / f"confirmation-{trial.N}-{seed}.json"
        archived = json.loads(receipt.read_bytes())
        trial.validate(archived, seed)
        yield str(seed), receipt, archived, trial.specification(trial.N, "confirmation", seed)
    for seed in masks.SEEDS:
        for mask in masks.MASKS:
            receipt = masks.OUTPUT / f"m5-{trial.N}-{mask}-{seed}.json"
            archived = json.loads(receipt.read_bytes())
            assert (archived["n"], archived["seed"], archived["cohort"]) == (trial.N, seed, mask)
            assert archived["sources"] == masks.sources()
            assert tuple(archived["labels"]) == masks.METHODS
            for method in masks.METHODS:
                error = archived["errors"][method]
                assert error["passed"] and error["entries"] == trial.N**2
                assert error["sha256"] == archived["warmup_hashes"][method]
            yield f"{mask}-{seed}", receipt, archived, masks.specification(mask, seed)


def export(destination):
    """Generate frozen assets once. The runtime does not import this module."""
    if not __debug__:
        raise RuntimeError("Build the plans with Python assertions enabled")
    files = {"native.mm": deferred_validation.driver_source().encode(),
             "probe.metal": (cycle_native.NATIVE + cycle_native.PROBE).encode()}
    reference = {}
    for key, receipt, archived, (plan, shaders, stats, _) in cases():
        payload = json.dumps(plan, sort_keys=True).encode()
        assert archived["plan_sha256"] == digest(payload)
        assert archived["order"] == plan["order"]
        assert archived["driver_sha256"] == digest(files["native.mm"])
        assert archived["shaders"] == {k:digest(v.encode()) for k,v in shaders.items()}
        assert archived["stats"] == stats
        assert archived["buffer_bytes"] == dict(plan["buffers"], a=4*trial.N**2, b=4*trial.N**2)
        assert archived["limit"] == 2e-4 and plan["warmups"] == 1
        # Keep the plan's original shader filenames at runtime. Disambiguate
        # the per-mask pack/unpack kernels only inside the flat archive.
        names = {}
        for name, text in shaders.items():
            asset = archived["cohort"]+"-"+name if name.startswith("structured-") else name
            assert files.setdefault(asset, text.encode()) == text.encode()
            names[name] = asset
        files[f"plan-{key}.json"] = payload
        reference[key] = {"inputs": archived["inputs"], "outputs": archived["warmup_hashes"],
                          "receipt_sha256": digest(receipt.read_bytes()), "shaders": names,
                          "stats": stats}
    manifest = {"n": trial.N, "reference": reference,
                "sha256": {k:digest(v) for k,v in files.items()}}
    files["manifest.json"] = (json.dumps(manifest, sort_keys=True, indent=2)+"\n").encode()
    folder = Path(destination) / "metal_assets"
    folder.mkdir(parents=True, exist_ok=True)
    existing = [name for name in files if (folder/name).exists()]
    if existing:
        raise FileExistsError(f"Choose a new staging root, already present: {existing}")
    for name, data in files.items():
        with (folder/name).open("xb") as handle:
            handle.write(data)
    return manifest


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    manifest = export(args.destination)
    print("Verified Metal plans, shaders and native runner against all nine original records.")
