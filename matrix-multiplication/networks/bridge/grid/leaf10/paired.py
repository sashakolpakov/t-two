"""Matched W32 CUDA timings with the original depth-eleven fused tree.

Run with --order 16384 or 20480. The same map bank can be reused for both.
Each pair includes all input and output maps, with no event instrumentation
inside a timed invocation. Separate calls attribute the work to stages.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
GRID = HERE.parent
sys.path.insert(0, str(GRID))
import higher
from higher import ag, audit, plan_bank, signed_fused, run


def configuration(n):
    assert n in (16384,20480)
    return dict(side=8, strip=4 if n==16384 else 6)


def pins():
    names = ['paired.py', 'prefix_tiles.py', 'fusion.py']
    return higher.pins() | {'leaf10/'+name: sha256((HERE/name).read_bytes()).hexdigest()
                           for name in names}


def now():
    return datetime.now(timezone.utc).isoformat()


def measure_stages(cp, seq):
    marks = [cp.cuda.Event() for _ in range(len(seq)+1)]
    for mark, (kernel, grid, block, args) in zip(marks, seq):
        mark.record()
        kernel(grid, block, args)
    marks[-1].record()
    marks[-1].synchronize()
    result = Counter()
    for (kernel, *_), a, b in zip(seq, marks[:-1], marks[1:], strict=True):
        result[kernel.name] += cp.cuda.get_elapsed_time(a, b)
    return dict(result)


def measure(n, path, cache, config):
    import numpy as np
    import cupy as cp
    import fusion
    import bands
    import prefix_tiles
    assert os.environ['NVIDIA_TF32_OVERRIDE'] == os.environ['CUPY_TF32'] == '0'
    if not cache.exists():
        plan_bank.create(cache, 32)
    p = plan_bank.read(cache)
    choice, count, maps = audit.selection(n)
    u = choice['leaf']
    assert (p['t'], p['m'], p['maps'], p['q']*u) == (choice['t'], choice['m'], maps, n)
    old = json.loads((GRID/f'pairedfusion-{n}.json').read_bytes())
    audit.verify(old, n)
    assert old['bank_sha256'] == p['sha']
    rt = cp.cuda.runtime
    data = dict(start=now(), q=1, t=choice['t'], leaf=u, control='signed', candidate='weighted',
                seeds=list(ag.schedule.SEEDS), rounds=4, device=rt.getDeviceProperties(0)['name'].decode(),
                card=os.environ['CUDA_VISIBLE_DEVICES'], driver=rt.driverGetVersion(),
                runtime=rt.runtimeGetVersion(), cupy=cp.__version__, numpy=np.__version__, tf32=False,
                tolerance=ag.TOLERANCE, choice=choice, counts=count, source_sha256=pins(),
                maps=maps, plan_ms=p['plan_ms'], bank_sha256=p['sha'], schedule=config,
                variant='prefix-tiles', cases=[], diagnostics={})
    print('Preparing', n, config, flush=True)
    a, b, c = [cp.empty((1,n,n),'f') for _ in range(3)]
    inputs = []
    for previous in old['cases']:
        seed = previous['seed']
        arrays = list(ag.schedule.inputs(np, 1, n, seed))
        hashes = dict(zip('ab', map(ag.schedule.digest, arrays), strict=True))
        assert hashes == previous['inputs']
        a.set(arrays[0])
        b.set(arrays[1])
        ref, norm = ag.bsr.reference(cp, a, b, c, [[(0,0,0)]])
        inputs.append((seed, arrays, hashes, ref[0].get(), norm))
        del ref
    cp.get_default_memory_pool().free_all_blocks()
    before = perf_counter()
    original, amount, arena = bands.build(cp, p, u, a, b, c)
    base = inspect.getclosurevars(original).nonlocals['calls']
    cp.cuda.Stream.null.synchronize()
    build = (perf_counter()-before)*1000
    seed, arrays, _, ref, norm = inputs[0]
    a.set(arrays[0])
    b.set(arrays[1])
    def validate(fn):
        return higher.validate(cp, np, fn, c, ref, norm)
    def diagnose(key, seq, fn):
        result = validate(fn)
        assert result['sha256'] == old['cases'][0]['errors']['weighted']['sha256']
        samples = [measure_stages(cp, seq) for _ in range(2)]
        data['diagnostics'][key] = dict(seed=seed, error=result, stages_ms=samples)
        print(n, key, samples, flush=True)
    diagnose('original', base, original)
    # Isolate the effect of reordering by timing the fused kernel in
    # both prefix orders with the same resident data on the first seed.
    before = perf_counter()
    seq = fusion.replace(cp, base, u, config['strip'])
    compile_ms = (perf_counter()-before)*1000
    diagnose('fused', seq, prefix_tiles.function(seq))
    before = perf_counter()
    prefix_tiles.set_order(p, base, config['side'])
    weighted = prefix_tiles.function(seq)
    cp.cuda.Stream.null.synchronize()
    extra = compile_ms+(perf_counter()-before)*1000
    data['reorder_compile_ms'] = extra
    diagnose('updated', seq, weighted)
    before = perf_counter()
    tree, space = signed_fused.build(higher.Scratch(cp, arena), np, a, b, c,
                                     [[(0,0,0)]], count['depth'])
    cp.cuda.Stream.null.synchronize()
    timing = (perf_counter()-before)*1000
    for previous, (seed, arrays, hashes, ref, norm) in zip(old['cases'], inputs, strict=True):
        a.set(arrays[0])
        b.set(arrays[1])
        results = run.time_pair(cp, dict(signed=tree, weighted=weighted),
                                ag.orders(seed, 'signed', 4), validate)
        for method in ('weighted','signed'):
            assert results['errors'][method]['sha256'] == previous['errors'][method]['sha256']
        data['cases'].append(dict(seed=seed, inputs=hashes, entries=n*n, norm=norm,
            build_ms=dict(signed=timing, weighted=build+extra),
            workspace_bytes=dict(signed=space, weighted=amount), **results))
        print(n, seed, results['gpu_ms'], flush=True)
    data.update(end=now(), summary=ag.summarize(data))
    audit.verify(data, n)
    with path.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')
    print(n, data['summary'], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--order', type=int, choices=(16384,20480), required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--cache', type=Path, default=GRID/'bank32')
    ap.add_argument('--card', type=int, default=0)
    args = ap.parse_args()
    if not __debug__ or args.output.exists() or args.card<0:
        ap.error('Enable assertions, choose a nonnegative card and use a new output file')
    os.environ.update(NVIDIA_TF32_OVERRIDE='0', CUPY_TF32='0', CUDA_VISIBLE_DEVICES=str(args.card))
    measure(args.order, args.output, args.cache, configuration(args.order))
