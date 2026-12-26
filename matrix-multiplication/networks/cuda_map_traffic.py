"""Check logical FP32 bytes transferred by the original dense CUDA maps at 10,240.

Count accesses in the frozen straight-line source times active threads.
Exclude GEMMs, integer addresses, cache effects, registers and spills.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ACCESS = re.compile(r"\w+\[[ij]\+\d+u\]([+-]?=)?")


def main():
    if not __debug__:
        raise SystemExit("enable assertions")
    with ZipFile(HERE/"t-two-repro.pyz") as z:
        digests = json.loads(z.read("cuda-trials/a6000-0-20261222.json"))["sources"]
        def read(name):
            raw = z.read("plans/10240/"+name)
            assert sha256(raw).hexdigest()==digests[name]
            return raw.decode()
        for label,steps in json.loads(read("plan.json"))["methods"].items():
            kernels = {}
            for part in read(label+".cu").split('extern "C" __global__ void ')[1:]:
                name = part.split("(")[0]
                body = part.split("{")[1].split("}")[0]
                ops = Counter(ACCESS.findall(body))
                assert sum(ops.values())==body.count("[")==body.count("]")
                kernels[name] = ops
            total = Counter()
            for step in steps:
                if "gemm" not in step:
                    for op, count in kernels[step["name"]].items():
                        total[op] += count*step["threads"]
            load = 4*(total[""]+total["+="]+total["-="])
            store = 4*(total["="]+total["+="]+total["-="])
            print(label,"read",load,"write",store,"total",load+store,"minus-update reads",4*total["-="])
            assert (load,store)=={"d2":(12742295552,11374952448),
                                  "hs2":(5603328000,5754060800)}[label]


if __name__=="__main__":
    main()
