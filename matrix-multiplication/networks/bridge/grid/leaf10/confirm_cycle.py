"""Fresh inputs and permutations for the frozen tiled 16-group cycle."""
import argparse
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import confirm
from confirm import ag, run, now
TRAFFIC = confirm.paired.GRID/'traffic'
sys.path.insert(0, str(TRAFFIC))
import tiled_cycle as tiled

N = 32768


def pins():
    return tiled.pins() | {'leaf10/'+k: sha256((Path(__file__).parent/k).read_bytes()).hexdigest()
                           for k in ('confirm_cycle.py', 'confirm.py')}


def case(cp, np, plan, i):
    seed = confirm.SEEDS[i]
    left, right, dest, groups = ag.schedule.geometry(16, seed)
    a, b, c = [cp.empty((len(blocks), 2048, 2048), 'f') for blocks in (left, right, dest)]
    hashes = {}
    for buf, key, arr in zip((a,b), 'ab', ag.schedule.inputs(np,16,2048,seed), strict=True):
        hashes[key] = ag.schedule.digest(arr)
        buf.set(arr)
        del arr
    ref, norm = ag.bsr.reference(cp, a, b, c, groups)
    cp.get_default_memory_pool().free_all_blocks()
    start = perf_counter()
    register, scratch = tiled.sparse_join.build(cp, np, a, b, c, groups, plan)
    previous, projection = tiled.projection.bind(cp, np, plan, register)
    weighted, layout = tiled.locality.bind(cp, np, plan, register, previous)
    cp.cuda.Stream.null.synchronize()
    grid_ms = 1000*(perf_counter()-start)
    row = dict(seed=seed, inputs=hashes, entries=c.size, norm=norm, plan=layout,
               projection=projection, control_order=list(confirm.control_order(i)), pairs={})
    def check(fn):
        return run.validate(cp, fn, c, ref, norm)
    # Confirm the same summation order using the preceding projection on each new support.
    row['previous'] = check(previous)
    for name in confirm.control_order(i):
        start = perf_counter()
        if name == 'signed':
            control, size = tiled.sparse_control.build(cp, np, a, b, c, groups, 8)
        else:
            control, size = run.direct(cp, a, b, c, groups)
        cp.cuda.Stream.null.synchronize()
        ms = 1000*(perf_counter()-start)
        result = run.time_pair(cp, {name: control, 'weighted': weighted},
                               ag.orders(seed, name, confirm.ROUNDS), check)
        assert result['errors']['weighted'] == row['previous']
        row['pairs'][name] = dict(build_ms={name: ms, 'weighted': grid_ms},
                                  workspace_bytes={name: size, 'weighted': scratch}, **result)
        print(N, seed, name, result['gpu_ms'], flush=True)
        del control
    return row


def measure():
    import cupy as cp
    import numpy as np
    import stream
    assert os.environ['NVIDIA_TF32_OVERRIDE'] == os.environ['CUPY_TF32'] == '0'
    choice, best = tiled.selected.shared(16, 2048)
    count = ag.counts(16, 16, 4)
    assert count['weighted']['ops'] == choice['ops'] and count['signed']['ops'] == best
    rt = cp.cuda.runtime
    data = dict(start=now(), n=N, seeds=list(confirm.SEEDS), rounds=confirm.ROUNDS,
                choice=choice, counts=count, source_sha256=pins(), tf32=False,
                device=rt.getDeviceProperties(0)['name'].decode(), card=os.environ['CUDA_VISIBLE_DEVICES'],
                driver=rt.driverGetVersion(), runtime=rt.runtimeGetVersion(), numpy=np.__version__,
                cupy=cp.__version__, tolerance=ag.TOLERANCE, cases=[])
    start = perf_counter()
    plan = stream.plan(16)
    data['plan_ms'] = 1000*(perf_counter()-start)
    assert plan['maps'] == [count[k] for k in ('alpha','beta','gamma')]
    for i in range(len(confirm.SEEDS)):
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        data['cases'].append(case(cp, np, plan, i))
    return dict(data, end=now(), peak_host_bytes=run.peak_rss())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--card', type=int, default=0)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if not __debug__ or args.card < 0 or args.output.exists() or args.output.is_symlink():
        p.error('Use assertions, a nonnegative card and a new output file')
    os.environ.update(NVIDIA_TF32_OVERRIDE='0', CUPY_TF32='0', CUDA_VISIBLE_DEVICES=str(args.card))
    data = measure()
    with args.output.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')
