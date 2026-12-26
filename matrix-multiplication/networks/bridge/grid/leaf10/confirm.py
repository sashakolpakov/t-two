"""Out-of-sample dense comparisons of the frozen grouped grid, in separate pairs.

Use one process per order. Generate the FP64 references before building the
shared arena. Each comparator gets its own grid times and balanced rounds.
"""
import argparse
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
from time import perf_counter

import paired
from paired import ag, audit, higher, now, plan_bank, run, signed_fused

SEEDS = (64001, 64002, 64003)
ORDERS = (16384, 20480)
CONTROLS = ('signed', 'direct')
ROUNDS = 4


def pins():
    return paired.pins() | {'leaf10/confirm.py': sha256(Path(__file__).read_bytes()).hexdigest()}


def control_order(i):
    return CONTROLS if i % 2 == 0 else CONTROLS[::-1]


def measure(n, bank):
    import numpy as np
    import cupy as cp
    import bands
    import fusion
    import prefix_tiles

    assert os.environ['NVIDIA_TF32_OVERRIDE'] == os.environ['CUPY_TF32'] == '0'
    assert set(SEEDS).isdisjoint(ag.schedule.SEEDS)
    if not bank.exists():
        plan_bank.create(bank, 32)
    p = plan_bank.read(bank)
    original = json.loads((paired.HERE/f'prefix-{n}.json').read_bytes())
    choice, counts, maps = audit.selection(n)
    config = paired.configuration(n)
    u = choice['leaf']
    assert (p['t'], p['m'], p['maps'], p['q']*u) == (choice['t'], choice['m'], maps, n)
    assert original['schedule'] == config and original['bank_sha256'] == p['sha']
    assert original['source_sha256'] == paired.pins() and original['counts'] == counts
    rt = cp.cuda.runtime
    data = dict(start=now(), n=n, seeds=list(SEEDS), rounds=ROUNDS, counts=counts, choice=choice,
                maps=maps, schedule=config, plan_ms=p['plan_ms'], bank_sha256=p['sha'],
                source_sha256=pins(), device=rt.getDeviceProperties(0)['name'].decode(),
                card=os.environ['CUDA_VISIBLE_DEVICES'], driver=rt.driverGetVersion(),
                runtime=rt.runtimeGetVersion(), cupy=cp.__version__, numpy=np.__version__,
                tf32=False, tolerance=ag.TOLERANCE, cases=[])
    groups = [[(0, 0, 0)]]
    a, b, c = [cp.empty((1,n,n), 'f') for _ in range(3)]
    inputs = []
    for seed in SEEDS:
        arrays = list(ag.schedule.inputs(np, 1, n, seed))
        hashes = dict(zip('ab', map(ag.schedule.digest, arrays), strict=True))
        a.set(arrays[0])
        b.set(arrays[1])
        ref, norm = ag.bsr.reference(cp, a, b, c, groups)
        inputs.append((seed, arrays, hashes, ref[0].get(), norm))
        del ref
        print(n, 'FP64 reference', seed, flush=True)
    cp.get_default_memory_pool().free_all_blocks()

    def timed_build(builder):
        start = perf_counter()
        fn, size = builder()
        cp.cuda.Stream.null.synchronize()
        return fn, size, 1000*(perf_counter()-start)

    start = perf_counter()
    fn, amount, arena = bands.build(cp, p, u, a, b, c)
    base = inspect.getclosurevars(fn).nonlocals['calls']
    seq = fusion.replace(cp, base, u, config['strip'])
    prefix_tiles.set_order(p, base, config['side'])
    weighted = prefix_tiles.function(seq)
    cp.cuda.Stream.null.synchronize()
    build_ms = 1000*(perf_counter()-start)
    controls = {
        'signed': timed_build(lambda: signed_fused.build(
            higher.Scratch(cp, arena), np, a, b, c, groups, counts['depth'])),
        'direct': timed_build(lambda: run.direct(cp, a, b, c, groups)),
    }
    print(n, 'starting balanced trials', flush=True)
    for i, (seed, arrays, hashes, ref, norm) in enumerate(inputs):
        a.set(arrays[0])
        b.set(arrays[1])
        def validate(method):
            return higher.validate(cp, np, method, c, ref, norm)
        row = dict(seed=seed, inputs=hashes, entries=n*n, norm=norm,
                   control_order=list(control_order(i)), pairs={})
        for name in control_order(i):
            control, size, ms = controls[name]
            result = run.time_pair(cp, {name: control, 'weighted': weighted},
                                   ag.orders(seed, name, ROUNDS), validate)
            row['pairs'][name] = dict(build_ms={name: ms, 'weighted': build_ms},
                                      workspace_bytes={name: size, 'weighted': amount}, **result)
            print(n, seed, name, result['gpu_ms'], flush=True)
        assert row['pairs']['signed']['errors']['weighted'] == row['pairs']['direct']['errors']['weighted']
        data['cases'].append(row)
    data.update(end=now(), peak_host_bytes=run.peak_rss())
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--order', type=int, required=True, choices=ORDERS)
    parser.add_argument('--card', type=int, default=0)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or args.card < 0 or args.output.exists() or args.output.is_symlink():
        parser.error('Use assertions, a nonnegative card and a new output file')
    os.environ.update(NVIDIA_TF32_OVERRIDE='0', CUPY_TF32='0', CUDA_VISIBLE_DEVICES=str(args.card))
    result = measure(args.order, args.cache)
    with args.output.open('x') as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write('\n')
