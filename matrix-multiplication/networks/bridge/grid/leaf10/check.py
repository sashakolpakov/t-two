"""Check dense W32 pairs and isolated stage timings, or run the pair on CUDA."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

import paired
from paired import GRID, HERE, audit

ORDERS = (16384, 20480)
STAGES = ('original', 'fused', 'updated')


def verify(data, n):
    previous = json.loads((GRID/f'pairedfusion-{n}.json').read_bytes())
    for record in (previous, data):
        audit.verify(record, n)
    assert data['variant'] == 'prefix-tiles'
    assert data['schedule'] == paired.configuration(n)
    assert data['source_sha256'] == paired.pins()
    assert data['counts']['depth'] == 11 and data['leaf'] == n // 2048
    assert data['bank_sha256'] == previous['bank_sha256']
    assert 0 < data['reorder_compile_ms'] < math.inf
    for before, after in zip(previous['cases'], data['cases'], strict=True):
        for label in ('inputs','seed','order','workspace_bytes'):
            assert before[label] == after[label], label
        for method in ('weighted','signed'):
            assert after['errors'][method]['sha256'] == before['errors'][method]['sha256']
    diag = data['diagnostics']
    assert set(diag) == set(STAGES)
    for stage in STAGES:
        tests = diag[stage]
        assert tests['seed'] == data['seeds'][0]
        assert tests['error'] == data['cases'][0]['errors']['weighted']
        assert len(tests['stages_ms']) == 2
        for run in tests['stages_ms']:
            middle = {'points','recover'} if stage == 'original' else {'fused'}
            assert set(run) == {'layout','apply','resume'} | middle
            assert all(0 < ms < math.inf for ms in run.values())
    return data['summary']


def diagnostics(data):
    for stage in STAGES:
        samples = data['diagnostics'][stage]['stages_ms']
        def elapsed(*keys):
            return round(median(sum(r.get(k, 0) for k in keys) for r in samples), 8)
        yield dict(n=data['counts']['n'], stage=stage, calls=len(samples),
                   layout_ms=elapsed('layout'), maps_ms=elapsed('apply'),
                   points_ms=elapsed('points') if stage=='original' else '',
                   recovery_ms=elapsed('recover') if stage=='original' else '',
                   combined_ms=elapsed('points','recover','fused'), resume_ms=elapsed('resume'),
                   measured_ms=elapsed(*samples[0]))


def csv_bytes(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def check(directory, orders, write=False, archived=False):
    pairs, stages = [], []
    for n in sorted(orders):
        path = directory/f'prefix-{n}.json'
        data = json.loads(path.read_bytes())
        if archived:
            assert data['device'] == 'NVIDIA RTX A6000'
            assert str(data['card']) == ('1' if n==16384 else '0')
        pairs.append(dict(source=path.name, **verify(data,n)))
        stages.extend(diagnostics(data))
    for name, rows in [('prefix.csv',pairs), ('prefix-stages.csv',stages)]:
        path = directory/name
        contents = csv_bytes(rows)
        if write:
            path.write_bytes(contents)
        assert path.read_bytes() == contents, path
        print(contents.decode(), end='')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--orders', type=int, nargs='+', choices=ORDERS, default=ORDERS)
    p.add_argument('--card', type=int, default=0)
    p.add_argument('--output', type=Path)
    action = p.add_mutually_exclusive_group()
    action.add_argument('--run', action='store_true')
    action.add_argument('--write', action='store_true')
    action.add_argument('--check', type=Path, help='directory of separate live results')
    args = p.parse_args()
    if not __debug__ or args.card<0 or len(args.orders)!=len(set(args.orders)):
        p.error('Enable assertions, use a nonnegative card and choose distinct orders')
    if args.run:
        if not args.output or args.output.exists():
            p.error('Use a fresh --output directory')
        out = args.output.resolve()
        out.mkdir()
        # Separate processes release device allocations between orders.
        with TemporaryDirectory(dir=out) as tmp:
            for n in args.orders:
                subprocess.run([sys.executable,'-B',HERE/'paired.py','--order',str(n),
                                '--cache',Path(tmp)/'bank32','--card',str(args.card),
                                '--output',out/f'prefix-{n}.json'], check=True)
        check(out, args.orders, write=True)
    elif args.output:
        p.error('--output requires --run')
    elif args.check:
        check(args.check, args.orders)
    else:
        if sorted(args.orders)!=list(ORDERS):
            p.error('Use both orders to verify the archived tables')
        check(HERE, ORDERS, write=args.write, archived=True)


if __name__ == '__main__':
    main()
