"""Check the A6000 records and report within-round comparisons."""
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from cuda_schedule import export

root = Path(__file__).resolve().parent
names = ("d2", "hs2", "cublas")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check():
    with TemporaryDirectory() as tmp:
        export(Path(tmp))
        hashes = {name: digest(Path(tmp)/name) for name in ("plan.json","d2.cu","hs2.cu")}
    hashes["cuda_trials.py"] = digest(root/"cuda_trials.py")
    inputs = {}
    for gpu in range(2):
        runs = []
        for seed in range(20261222,20261225):
            record = root/"cuda-trials"/f"a6000-{gpu}-{seed}.json"
            apple = root/"confirmation-trials"/f"confirmation-10240-{seed}.json"
            r = json.loads(record.read_text())
            assert seed == json.loads(apple.read_text())["seed"]
            assert set(r["inputs"]) == {"a", "b"}
            assert all(len(bytes.fromhex(h)) == 32 for h in r["inputs"].values())
            assert inputs.setdefault(seed,r["inputs"]) == r["inputs"]
            assert r["sources"] == hashes and r["tf32"] is False
            assert (r["seed"],r["n"],r["device"]) == (seed,10240,"NVIDIA RTX A6000")
            assert sorted(map(tuple,r["order"])) == sorted(itertools.permutations(names))
            for name in names:
                assert 0 <= r["relative_frobenius"][name] < 2e-4
            runs.append(r)
        print(gpu,"max error",*[max(r["relative_frobenius"][k] for r in runs) for k in names])
        for metric in ("samples_ms","wall_ms"):
            times = {k:[] for k in names}
            for r in runs:
                for k in names:
                    row = r[metric][k]
                    assert len(row)==6 and all(math.isfinite(t) and t>0 for t in row)
                    times[k].extend(row)
            print(gpu,metric,{k:round(median(v),3) for k,v in times.items()})
            for other in names[1:]:
                ratios = [x/y for x,y in zip(times["d2"],times[other])]
                print("D2 vs",other,"wins",sum(q<1 for q in ratios),"ratio",median(ratios))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    check()
