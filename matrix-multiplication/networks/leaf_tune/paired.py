"""Apply a common explicit FP32 cuBLASLt kernel to the two unchanged schedules."""
from pathlib import Path
from unittest.mock import patch
import json

from sweep import ptr,ref,call,descriptors
from screen import cp,load

ALGORITHM = "20/24/26/0/0"


class LeafLibrary:
    """Retain a library handle and per-shape descriptors for a full experiment."""
    def __init__(self):
        self.handle = ptr()
        self.configs = {}
        call("Create",ref(self.handle))

    def bind(self,x,y,z,mode="NN",algorithm=ALGORITHM):
        b,m,k = z.shape
        assert mode in ("NN","TN","NT")
        assert x.shape==((b,k,m) if mode=="TN" else (b,m,k))
        assert y.shape==(b,k,k)
        assert all(a.flags.c_contiguous and a.dtype==cp.float32 for a in (x,y,z))
        key = b,m,k,mode
        if key not in self.configs:
            self.configs[key] = descriptors(self.handle,b,m,k,0,mode)
        return self.configs[key].bind(algorithm,x,y,z)

    def close(self):
        for cfg in self.configs.values():
            cfg.close()
        call("Destroy",self.handle)


def replace(tasks,library):
    # Keep all map calls and argument arrays alive in the original task list.
    queue = []
    for fn,args,kwargs in tasks:
        if fn is cp.matmul:
            queue.append((library.bind(*args,kwargs['out']),(),{}))
        else:
            queue.append((fn,args,kwargs))
    def run():
        for fn,args,kwargs in queue:
            fn(*args,**kwargs)
    return run


def main():
    output,meta,tasks,a,b,out = load()
    import timing
    import d2_pairs_cuda as pairs
    meta.update(timing.guard(9),n=10240,algorithm=ALGORITHM,
                paired_sha256=timing.digest(__file__),
                sweep_sha256=timing.digest(Path(__file__).with_name("sweep.py")),
                relative_error_limit=pairs.TOLERANCE,cases=[])
    lib = LeafLibrary()
    methods = {key:replace(tasks[key],lib) for key in pairs.LABELS}
    with patch.object(pairs.sm,"TOLERANCE",pairs.TOLERANCE):
        for seed in pairs.SEEDS:
            hashes = timing.generate(a,b,seed,"normal")
            case = pairs.time_pair(methods,a,b,out,seed)
            case['hashes'] = hashes
            meta['cases'].append(case)
            pairs.report([case],*pairs.LABELS)
    lib.close()
    pairs.report(meta['cases'],*pairs.LABELS)
    with output.open("x") as f:
        json.dump(meta,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
