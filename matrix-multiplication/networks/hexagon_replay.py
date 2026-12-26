"""Replay the original M5 D2/HS2 experiment or verify an independent replay."""
import argparse
import csv
from io import StringIO
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import check_confirmation_trials as audit
import confirmation_trials as trial

ORIGINAL = trial.ROOT
PUBLISHED = HERE / "hexagon-replay"


def summary(records):
    rows = [audit.summarize([d]) for d in records] + [audit.summarize(records)]
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def verify(directory):
    older = sorted((trial.h.ROOT/"half-trials").glob("half-10240-*.json"))
    assert len(older) == 3
    reference = json.loads(older[0].read_bytes())
    originals = [audit.verify(seed, reference) for seed in trial.SEEDS]
    assert summary(originals) == (ORIGINAL/"summary.csv").read_text()
    with patch.object(trial, "ROOT", directory):
        replay = [audit.verify(seed, reference) for seed in trial.SEEDS]
    # The replay must execute the old program and inputs, including the shuffled
    # method order. Only compare results after verifying the new timing records.
    same = ("seed", "device", "inputs", "sources", "plan_sha256", "driver_sha256",
            "shaders", "stats", "order", "warmups", "warmup_order", "buffer_bytes",
            "warmup_hashes", "limit", "metal_fast_math", "mps_allow_reduced_precision")
    for old,new in zip(originals, replay, strict=True):
        for key in same:
            assert old[key] == new[key], (new["seed"],key)
        assert old["measured_end_unix"] < new["measured_start_unix"]
        for label in trial.LABELS:
            assert old["errors"][label]["sha256"] == new["errors"][label]["sha256"]
    assert all(a["measured_end_unix"] < b["measured_start_unix"]
               for a,b in zip(replay,replay[1:]))
    return summary(replay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", type=Path, metavar="NEW_DIRECTORY",
                      help="time all three original input pairs on the M5")
    mode.add_argument("--check", type=Path, nargs="?", const=PUBLISHED, metavar="DIRECTORY",
                      help="audit both sessions without Metal (default: published replay)")
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    directory = (args.replay or args.check).resolve()
    if directory == ORIGINAL.resolve():
        parser.error("the replay must be separate from the original experiment")
    if args.replay:
        directory.mkdir(exist_ok=False)
        # Preserve every step of the original protocol, changing only the output path.
        with patch.object(trial,"ROOT",directory):
            for seed in trial.SEEDS:
                trial.run(seed)
    data = verify(directory)
    path = directory/"summary.csv"
    if args.replay:
        with path.open("x") as f:
            f.write(data)
    else:
        assert path.read_text() == data, "replay summary does not match the raw clocks"
    print(data, end="")


if __name__ == "__main__":
    main()
