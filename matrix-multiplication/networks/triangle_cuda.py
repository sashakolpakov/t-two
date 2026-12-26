"""Compare the minimum-noise triangle and signed stencil on identical CUDA inputs."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import structured_cuda as cuda
import structured_metal as sm
import triangle

BASE = cuda.circuits
HERE = cuda.HERE


def triangle_source(k):
    circuit = triangle.gates()
    signs = [[{ij:1 if v>0 else -1 for ij,v in form.items()} for form in term] for term in circuit]
    maps = sm.transforms(signs,3,k)
    weights = [[abs(v) for term in circuit for v in term[slot].values()] for slot in (0,1)]
    weights.append([abs(term[2][ij]) for i in range(9) for ij in [divmod(i,3)]
                    for term in circuit if ij in term[2]])
    declarations = []
    for rows,values,label in zip(maps,weights,("left","right","dest"),strict=True):
        assert sum(map(len,rows)) == len(values)
        numbers = ",".join(f"{v:.10e}f" for v in values)
        declarations.append(f"__constant__ float {label}_weight[] = {{{numbers}}};")
    # Add exactly one FP32 coefficient read per nonzero entry to the signed packer.
    code = cuda.kernel(maps,3,k,None)
    for old,new in (("const int *entry, int gate","const int *entry, const float *weight, int gate"),
                    ("left_entry, gate","left_entry, left_weight, gate"),
                    ("right_entry, gate","right_entry, right_weight, gate"),
                    ("a[pos + abs(e)-1];","a[pos + abs(e)-1] * weight[i];"),
                    ("z[gate*area+pos];","z[gate*area+pos] * dest_weight[i];")):
        assert code.count(old)==1
        code = code.replace(old,new)
    return "\n".join(declarations)+"\n"+code


def plans(q,k,upper):
    assert (q,k,upper)==(3,1024,True)
    yield "triangle",13,k,triangle_source(k)
    for plan in BASE(q,k,upper):
        if plan[0] != "dense_strassen":
            yield plan


def sources():
    return cuda.sources() | {p.name:sm.digest(p.read_bytes())
                             for p in (Path(__file__),Path(triangle.__file__))}


def run():
    import cupy as cp
    import timing
    data = dict(environment=timing.guard(4),source_sha256=sources(),cases=[])
    with patch.object(cuda,"circuits",plans):
        for seed in cuda.SEEDS:
            case = cuda.measure(cp,timing,3,1024,True,seed)
            data["cases"].append(case)
            cp.get_default_memory_pool().free_all_blocks()
    return data


def audit(report,device):
    if device=="A6000":
        assert report["source_sha256"] == sources() and not report["environment"]["tf32"]
        assert report["environment"]["device"] == "NVIDIA RTX A6000"
        direct = "dense_cublas"
        initial = "structured-a6000.json"
    else:
        assert report["source_sha256"]["triangle.py"] == sm.digest(Path(triangle.__file__).read_bytes())
        direct = "dense_mps"
        initial = "structured-m5-large.json"
    original = {c["seed"]:c for c in json.loads((HERE/initial).read_text())["cases"]
                if c["upper"] and c["tile"]==1024 and c["outer"]==3}
    labels = ["triangle","structured","masked_classical",direct]
    cases = report["cases"]
    for seed,c in zip(cuda.SEEDS,cases,strict=True):
        assert (c["seed"],c["outer"],c["tile"],c["upper"]) == (seed,3,1024,True)
        assert c["input_sha256"] == original[seed]["input_sha256"]
        if device=="A6000":
            for label,r,k,source in plans(3,1024,True):
                assert c["maps"][label] == dict(block_products=r,tile=k,cu_sha256=sm.digest(source.encode()))
        else:
            assert c["gpu_raw"]["device"] == "Apple M5"
        sm.paired_stats(c["gpu_raw"],labels,["triangle"],sm.paired_order(seed,2,labels))
        errors = [c["gpu_error"][m]["relative_frobenius"] for m in labels]
        assert all(0<=e<=sm.TOLERANCE for e in errors)
        print(device,seed,"errors",errors,"reduction %",100*(1-errors[0]/errors[1]))
    for clock in ("samples_ms","submit_ms"):
        times = {m:[t for c in cases for t in c["gpu_raw"][clock][m]] for m in labels}
        print(clock,"median ms", {m:round(median(v),6) for m,v in times.items()})
        for m in labels[1:]:
            diffs = [100*(1-x/y) for x,y in zip(times["triangle"],times[m],strict=True)]
            print(m, f"{median(diffs):+.2f}% {sum(x>0 for x in diffs)}/{len(diffs)}")


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,help="run on CUDA, otherwise audit archived results")
    args = parser.parse_args()
    if not __debug__ or (args.output and args.output.exists()):
        parser.error("enable assertions and choose a new output file")
    triangle.check()
    if args.output:
        result = run()
        audit(result,"A6000")
        with args.output.open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
    else:
        for device in ("M5","A6000"):
            audit(json.loads((HERE/f"triangle-{device.lower()}.json").read_text()),device)
