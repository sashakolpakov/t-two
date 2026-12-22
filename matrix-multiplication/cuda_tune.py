"""Screen compiler and block-size choices on the linear maps, excluding GEMMs."""
import inspect
import json
from pathlib import Path
from statistics import median

from cuda_trials import build, cp


def screen():
    plan=json.loads(Path("plan.json").read_text())
    pool={k:cp.zeros(v//4,"f4") for k,v in plan["buffers"].items()}
    original=cp.RawModule
    results=[]
    for flags in [(),("--restrict",)]:
        for name,steps in plan["methods"].items():
            assert all(len(set(s["buffers"]))==len(s["buffers"]) for s in steps)
            def module(**kw):
                kw["options"]+=flags
                return original(**kw)
            cp.RawModule=module
            try:
                run=build(name,steps,pool)
            finally:
                cp.RawModule=original
            tasks=inspect.getclosurevars(run).nonlocals["tasks"]
            for block in (128,64,32,256):
                ops=[]
                for s,(fn,args,_) in zip(steps,tasks):
                    if "gemm" in s:
                        continue
                    size=min(block,fn.max_threads_per_block)
                    assert s["threads"]%size==0
                    ops.append((fn,(s["threads"]//size,),(size,),args[2]))
                a,b=cp.cuda.Event(),cp.cuda.Event()
                samples=[]
                for _ in range(9):
                    a.record()
                    for fn,grid,dim,args in ops:
                        fn(grid,dim,args)
                    b.record()
                    b.synchronize()
                    samples.append(cp.cuda.get_elapsed_time(a,b))
                print(name,flags,block,median(samples[2:]),flush=True)
                results.append(dict(name=name,flags=flags,block=block,ms=samples[2:]))
    Path("screen.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    screen()
