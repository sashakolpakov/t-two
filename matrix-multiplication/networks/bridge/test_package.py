"""Offline regression tests for selected-grids.pyz. Run python3 -B -S test_package.py."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


HERE = Path(__file__).resolve().parent
TRAFFIC = HERE / "grid" / "traffic"
PACKAGE = "selected-grids.pyz"


class SparseOutputDigests(unittest.TestCase):
    """Exercise both checkout verifiers without a GPU or a counter profile."""

    def test_standalone_timing_control_digests(self):
        self.addCleanup(setattr, sys, "path", sys.path)
        sys.path = [str(TRAFFIC), *sys.path]
        import check_cycle
        import tiled_check

        for checker in (check_cycle, tiled_check):
            raw = checker.EVENTS.read_bytes()
            data = json.loads(raw)
            checker.events(data, archived=False)
            for i, case in enumerate(data["cases"]):
                for control in ("signed", "direct"):
                    with self.subTest(checker=checker.__name__, seed=case["seed"], control=control):
                        changed = json.loads(raw)
                        pair = changed["cases"][i]["pairs"][control]
                        # Another seed's valid digest leaves the two passes in
                        # agreement and cannot be detected by format checks.
                        other = data["cases"][1-i]["pairs"][control]["errors"][control]
                        for key in ("errors", "replay"):
                            pair[key][control]["sha256"] = other["sha256"]
                        self.assertEqual(pair["errors"], pair["replay"])
                        reason = rf"{control} output SHA-256.*seed {case['seed']}"
                        with self.assertRaisesRegex(AssertionError, reason):
                            checker.events(changed, archived=False)


class SelectedGrids(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = TemporaryDirectory(prefix="test-package-", dir=HERE)
        cls.addClassCleanup(scratch.cleanup)
        cls.work = Path(scratch.name)
        shutil.copyfile(HERE / PACKAGE, cls.work / PACKAGE)
        # If a regression bypasses the card check, stop at the first CUDA
        # import in the live subprocess, even on a machine with CuPy installed.
        (cls.work / "cupy.py").write_text(
            "from pathlib import Path\n"
            "Path('unexpected-cuda-import').touch()\n"
            "raise RuntimeError('CUDA import in offline package test')\n"
        )

    def command(self, *args, success=True):
        env = dict(os.environ, PYTHONPATH=str(self.work), PYTHONNOUSERSITE="1")
        proc = subprocess.run(
            [sys.executable, "-B", "-S", PACKAGE, *args], cwd=self.work, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        self.assertFalse((self.work / "unexpected-cuda-import").exists(), proc.stdout)
        if success:
            self.assertEqual(proc.returncode, 0, proc.stdout)
        else:
            self.assertNotEqual(proc.returncode, 0, proc.stdout)

    def receipts(self, prefix):
        # Neither the current directory nor the supplied filenames have the
        # checkout layout. Only the archive can supply the verification code.
        events, counters = "timing input.json", "profile input.json"
        for field, name in (("events", events), ("counters", counters)):
            shutil.copyfile(TRAFFIC / f"{prefix}-{field}.json", self.work / name)
        return events, counters

    def test_exports(self):
        for mode, prefix in (("tiled", "tiled"), ("projection", "cycle")):
            events, counters = self.receipts(prefix)
            for profile in (False, True):
                with self.subTest(mode=mode, profile=profile):
                    dest = self.work / f"{mode}-{'full' if profile else 'timing'}"
                    args = ["--check", mode, "--events", events]
                    expected = [f"{prefix}-pairs.csv"]
                    if mode == "tiled":
                        expected.append("tiled-stages.csv")
                    if profile:
                        args.extend(["--counters", counters])
                        expected.append(f"{prefix}-transfer.csv")
                    self.command(*args, "--output", dest.name)
                    self.assertCountEqual([f.name for f in dest.glob("*.csv")], expected)
                    for name in expected:
                        self.assertEqual((dest / name).read_bytes(), (TRAFFIC / name).read_bytes(), name)

    def test_remote_repeat(self):
        # A separate SSH invocation used the same inputs. Its measurements
        # stay outside the original eight rounds and the counter calibration.
        repeat = HERE.parent / "repro" / "runs" / "tiled"
        events = repeat / "tiled-events.json"
        dest = self.work / "remote-repeat"
        self.command("--check", "tiled", "--events", events, "--output", dest.name)
        for name in ("tiled-pairs.csv", "tiled-stages.csv"):
            self.assertEqual((dest / name).read_bytes(), (repeat / "tables" / name).read_bytes())
        original = json.loads((TRAFFIC / events.name).read_bytes())
        fresh = json.loads(events.read_bytes())
        for key in ("choice", "counts", "source_sha256", "device", "card", "tf32"):
            self.assertEqual(original[key], fresh[key], key)
        self.assertLess(original["end"], fresh["start"])
        for old, new in zip(original["cases"], fresh["cases"], strict=True):
            for key in ("seed", "inputs", "plan", "projection"):
                self.assertEqual(old[key], new[key], key)
            for control, pair in old["pairs"].items():
                other = new["pairs"][control]
                self.assertEqual(pair["order"], other["order"])
                for method, result in pair["errors"].items():
                    self.assertEqual(result["sha256"], other["errors"][method]["sha256"])

    def test_changed_signed_output_with_unchanged_profile(self):
        events, counters = self.receipts("tiled")
        args = ["--check", "tiled", "--events", events, "--counters", counters]
        self.command(*args)  # Also test a successful check without an export directory.
        data = json.loads((self.work / events).read_bytes())
        profile = json.loads((self.work / counters).read_bytes())
        pair = data["cases"][0]["pairs"]["signed"]
        old = profile["cases"][0]["observations"]["signed"]["sha256"]
        # Keep the timing and replay internally consistent while changing
        # their digest relative to the archived output and counter run.
        changed = ("1" if old[0] == "0" else "0") + old[1:]
        for key in ("errors", "replay"):
            self.assertEqual(pair[key]["signed"]["sha256"], old)
            pair[key]["signed"]["sha256"] = changed
        self.assertEqual(pair["errors"], pair["replay"])
        (self.work / events).write_text(json.dumps(data))
        self.command(*args, success=False)

    def test_prefix_rejects_unsupported_or_duplicate_orders(self):
        for orders in (("10240",), ("16384", "16384"), ("20480", "32768")):
            with self.subTest(orders=orders):
                self.command("--run", "prefix", "--orders", *orders,
                             "--output", "bad-prefix", success=False)
                self.assertFalse((self.work / "bad-prefix").exists())

    def test_mismatched_card_rejected_before_output_creation(self):
        events, _ = self.receipts("tiled")
        self.assertEqual(str(json.loads((self.work / events).read_bytes())["card"]), "1")
        dest = self.work / "wrong-card"
        self.command("--run", "tiled-traffic", "--card", "0", "--events", events,
                     "--output", dest.name, success=False)
        self.assertFalse(dest.exists())


if __name__ == "__main__":
    unittest.main()
