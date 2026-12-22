"""Attribute CUDA time to each stage with per-launch event pairs."""
import json
from pathlib import Path
from statistics import median
from collections import defaultdict
from cuda_trials import build, cp
import inspect

p=json.loads(Path("plan.json").read_text())
pool={k:cp.zeros(n//4,"f4") for k,n in p["buffers"].items()}
results={}
for name,steps in p["methods"].items():
    run=build(name,steps,pool)
    tasks=inspect.getclosurevars(run).nonlocals["tasks"]
    events=[cp.cuda.Event() for _ in range(len(tasks)+1)]
    run()
    cp.cuda.Stream.null.synchronize()
    rows=[]
    for _ in range(7):
        events[0].record()
        for event,(fn,args,kw) in zip(events[1:],tasks):
            fn(*args,**kw)
            event.record()
        events[-1].synchronize()
        rows.append([cp.cuda.get_elapsed_time(a,b) for a,b in zip(events,events[1:])])
    groups=defaultdict(list)
    for i,s in enumerate(steps):
        group=s["name"].split("_")[0].rstrip("0123456789")
        groups[group].append(i)
    results[name]=dict(groups=dict(groups),rows_ms=rows)
    for group,ids in groups.items():
        print(name,group,round(median(sum(row[i] for i in ids) for row in rows),3),flush=True)
    print(name,"total",median(map(sum,rows)),flush=True)
with open("profile.json","x") as f:
    json.dump(results,f)
    f.write("\n")
