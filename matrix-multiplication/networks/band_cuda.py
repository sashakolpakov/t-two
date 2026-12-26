"""Run a band-by-band extension with the original CUDA timing and validation path."""
from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import structured_cuda as cuda
import structured_metal as sm
import band_metal as band


def plans(q,k,upper):
    assert upper is False
    for name,(side,gates) in band.circuits(q).items():
        leaf = q*k//side
        code = cuda.kernel(sm.transforms(gates,side,leaf),side,leaf,None)
        yield name,len(gates),leaf,code


def sources():
    files = (Path(__file__),Path(band.__file__))
    return cuda.sources() | {p.name:sm.digest(p.read_bytes()) for p in files}


def run():
    import timing
    import cupy as cp
    data = dict(environment=timing.guard(4),source_sha256=sources(),cases=[])
    def inputs(q,k,upper,seed):
        assert upper is False
        return tuple(band.inputs(q,k,seed))
    # Replace only the mask and the signed forms. Leave both clocks and controls unchanged.
    with patch.multiple(cuda,inputs=inputs,circuits=plans):
        for q,seed in product(band.OUTER,band.SEEDS):
            case = cuda.measure(cp,timing,q,band.TILE,False,seed)
            case["right_mask"] = "band"
            data["cases"].append(case)
            cp.get_default_memory_pool().free_all_blocks()
    return data


def audit(report,device):
    if device == "A6000":
        assert report["source_sha256"] == sources()
        assert not report["environment"]["tf32"] and report["environment"]["device"] == "NVIDIA RTX A6000"
        direct = "dense_cublas"
    else:
        assert report["source_sha256"]["band_metal.py"] == sm.digest(Path(band.__file__).read_bytes())
        assert report["gpu_status"] == "measured"
        direct = "dense_mps"
    methods = ["structured","masked_classical","dense_strassen",direct]
    pairs = product(band.OUTER,band.SEEDS)
    for case,(q,seed) in zip(report["cases"],pairs,strict=True):
        assert (case["outer"],case["seed"],case["tile"],case["right_mask"]) == (q,seed,band.TILE,"band")
        raw = case["gpu_raw"]
        assert raw["warmups"] == 2
        if device == "M5":
            assert raw["device"] == "Apple M5" and not raw["mps_allow_reduced_precision"]
        for name,count,k,src in plans(q,band.TILE,False):
            entry = case["maps"][name]
            assert (entry["block_products"],entry["tile"]) == (count,k)
            if device == "A6000":
                assert entry["cu_sha256"] == sm.digest(src.encode())
        assert all(0 <= case["gpu_error"][m]["relative_frobenius"] <= sm.TOLERANCE for m in methods)
        order = sm.paired_order(seed,band.CYCLES,methods)
        assert case["paired"] == sm.paired_stats(raw,methods,["structured"],order)
    for q in band.OUTER:
        group = [c for c in report["cases"] if c["outer"]==q]
        print(device,q,"max relative errors",[max(c["gpu_error"][m]["relative_frobenius"] for c in group)
                                              for m in methods])
        for clock in ("samples_ms","submit_ms"):
            times = {m:[t for c in group for t in c["gpu_raw"][clock][m]] for m in methods}
            print(clock,"median ms", {m:round(median(v),5) for m,v in times.items()})
            for m in methods[1:]:
                pct = [100*(1-x/y) for x,y in zip(times["structured"],times[m],strict=True)]
                print(m, f"{median(pct):+.2f}% {sum(x>0 for x in pct)}/{len(pct)}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,help="run on CUDA, otherwise audit stored results on both devices")
    args = parser.parse_args()
    if not __debug__ or (args.output and args.output.exists()):
        parser.error("enable assertions and choose a new output file")
    if args.output:
        result = run()
        audit(result,"A6000")
        with args.output.open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
    else:
        for device in ("M5","A6000"):
            audit(json.loads((cuda.HERE/f"band-{device.lower()}.json").read_text()),device)
