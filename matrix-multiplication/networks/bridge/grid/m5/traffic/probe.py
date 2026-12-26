"""Enumerate Metal counter capabilities and test stage sampling on known compute work."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
RECORD = HERE/"m5.json"
FLAGS = ["clang++", "-std=c++17", "-O2", "-fobjc-arc", "-framework", "Foundation",
         "-framework", "Metal", "-framework", "IOKit"]
SOURCES = ("counters.mm", "compute.mm")


def hashes():
    return {name:sha256((HERE/name).read_bytes()).hexdigest() for name in (*SOURCES,"probe.py")}


def capture():
    output = dict(build=FLAGS, source_sha256=hashes(), start=datetime.now(timezone.utc).isoformat())
    with TemporaryDirectory(dir=HERE) as d:
        root = Path(d)
        for source in SOURCES:
            stem = Path(source).stem
            exe = root/stem
            subprocess.run([*FLAGS,str(HERE/source),"-o",exe],cwd=root,check=True)
            output[stem] = json.loads(subprocess.check_output([exe],cwd=root))
    output["end"] = datetime.now(timezone.utc).isoformat()
    return output


def audit(report, archived):
    assert report["build"] == FLAGS and report["source_sha256"] == hashes()
    assert report["start"] < report["end"]
    catalog, sample = report["counters"], report["compute"]
    assert catalog["device"] == sample["device"]
    assert catalog["sampling_points"]["stage"]
    sets = {s["name"]:s["counters"] for s in catalog["counter_sets"]}
    assert len(sets) == len(catalog["counter_sets"])
    assert sample["counter_set"] == "timestamp" and "GPUTimestamp" in sets["timestamp"]
    registry = catalog["performance_statistics"]
    fields = registry.get("numeric",[]) + registry.get("other",[])
    print(catalog["device"],catalog["os"])
    print("Metal sets",sets)
    print("Sampling points",[k for k,v in catalog["sampling_points"].items() if v])
    print("IOKit PerformanceStatistics",fields)
    if archived:
        assert catalog["device"] == "Apple M5" and sets == {"timestamp":["GPUTimestamp"]}
        assert sum(catalog["sampling_points"].values()) == 1
        assert catalog["matching_registry_service"] and registry["available"]
        assert len(fields) == 11 and [k for k in fields if "byte" in k.lower()] == ["TiledSceneBytes"]
        for filename in ("w16.json","shuffle.json","pair-shuffle.json"):
            data = json.loads((HERE.parent/filename).read_bytes())
            for row in data["cases"]:
                native = row["native"]
                assert native["device"] == catalog["device"] and native["os"] == catalog["os"]
    print("passes   logical read + write MiB   GPU ms    TiledSceneBytes before, after, delayed")
    for n, case in zip((1,8,32),sample["cases"],strict=True):
        assert case["passes"] == n and case["words_verified"] == 2**24
        assert case["logical_read_bytes"] == case["logical_write_bytes"] == n*64*2**20
        assert isfinite(case["gpu_ms"]) and case["gpu_ms"] > 0
        ticks = case["stage_timestamp_deltas"]
        assert len(ticks) == n and all(isinstance(t,int) and t>0 for t in ticks)
        values = case["TiledSceneBytes"]
        assert len(values)==3 and all(x is None or isinstance(x,int) for x in values)
        print(f'{n:6} {n*128:28} {case["gpu_ms"]:8.3f}    {values}')
    if archived:
        print("No Metal DRAM byte counter was advertised. Logical MiB are from the kernel definition.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run",type=Path,help="compile and record a new live probe on macOS")
    group.add_argument("--check",type=Path,default=RECORD,help="offline verification, default m5.json")
    args = parser.parse_args()
    if not __debug__ or (args.run and args.run.exists()):
        parser.error("Enable assertions and choose a new destination for live probes")
    if args.run:
        data = capture()
        audit(data,False)
        with args.run.open("x") as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write("\n")
    else:
        audit(json.loads(args.check.read_bytes()),args.check.resolve()==RECORD)
