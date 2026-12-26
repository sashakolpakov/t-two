"""Verify and export the fresh-seed experiments, or run the same trials again."""
import argparse
import csv
from datetime import datetime
import io
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

import confirm
import confirm_cycle as cycle
from confirm import ag, paired

HERE = Path(__file__).resolve().parent
ORDERS = (*confirm.ORDERS, cycle.N)
TABLES = ('confirm.csv', 'confirm-seeds.csv', 'confirm-rounds.csv')


# First 8 MiB of operand A, seed 64001, on the x86-64 Linux recording host.
# Check before building the multi-GiB bank. Full digests are still mandatory.
PREFIX_SHA256 = '1f90a1acc38a49b21f9757f31f2d4dda66530d0135bb7bfcd1d794bc33f528ac'


def probe_inputs():
    try:
        import numpy as np
    except ImportError:
        raise SystemExit('Input reconstruction needs NumPy. Offline verify uses only Python.') from None
    sample = np.random.default_rng(confirm.SEEDS[0]).standard_normal(2**21, dtype='f4')
    digest = ag.schedule.digest(sample)
    if digest != PREFIX_SHA256:
        raise SystemExit(
            f'Input stream differs at seed {confirm.SEEDS[0]} with NumPy {np.__version__}. '
            f'First 8 MiB digest {digest}, expected {PREFIX_SHA256}. '
            'Try the CUDA host with x86-64 Linux and NumPy 2.4.4. '
            'Offline verify and the separate Metal experiments do not require this stream.')
    print('Input prefix matches the Linux CUDA recording. Checking full digests.', flush=True)


def verify(data, n, *, archived=False, inputs=False):
    """Check the original carrier, exact pair order, errors and both clocks."""
    assert n in ORDERS and data['n'] == n
    assert datetime.fromisoformat(data['start']) < datetime.fromisoformat(data['end'])
    assert data['peak_host_bytes'] > 0
    assert data['rounds'] == confirm.ROUNDS and data['seeds'] == list(confirm.SEEDS)
    assert data['tf32'] is False and data['tolerance'] == ag.TOLERANCE
    assert all(data[k] for k in ('device','cupy','numpy','driver','runtime'))
    assert str(data['card']).isdigit()
    if archived:
        assert data['device'] == 'NVIDIA RTX A6000'
        assert str(data['card']) == ('1' if n == 20480 else '0')
    if n == cycle.N:
        q = 16
        prior = json.loads((cycle.TRAFFIC/'tiled-events.json').read_bytes())
        choice, price = cycle.tiled.selected.shared(q, 2048)
        count = ag.counts(q, 16, 4)
        assert count['signed']['ops'] == price and count['weighted']['ops'] == choice['ops']
        assert data['source_sha256'] == cycle.pins()
        assert prior['source_sha256'] == cycle.tiled.pins()
    else:
        q = 1
        prior = json.loads((HERE/f'prefix-{n}.json').read_bytes())
        choice, count, maps = paired.audit.selection(n)
        assert data['maps'] == maps and data['source_sha256'] == confirm.pins()
        assert prior['source_sha256'] == paired.pins()
        assert data['bank_sha256'] == prior['bank_sha256']
        assert data['schedule'] == prior['schedule'] == paired.configuration(n)
    assert data['choice'] == choice == prior['choice']
    assert data['counts'] == count == prior['counts']
    if n == cycle.N:
        space = prior['cases'][0]['shared_workspace_bytes']
        expected = dict(signed=space['signed'], weighted=space['register'], direct=space['direct'])
    else:
        expected = dict(prior['cases'][0]['workspace_bytes'], direct=0)
    previous = {x['seed'] for x in prior['cases']}
    hashes = {h for x in prior['cases'] for h in x['inputs'].values()}
    for i, (row, seed) in enumerate(zip(data['cases'], confirm.SEEDS, strict=True)):
        assert row['seed'] == seed and seed not in previous
        assert row['control_order'] == list(confirm.control_order(i))
        assert list(row['pairs']) == row['control_order']
        for h in row['inputs'].values():
            assert len(h) == 64 and h not in hashes
            hashes.add(h)
        a, b = [row['pairs'][k] for k in confirm.CONTROLS]
        assert a['errors']['weighted'] == b['errors']['weighted']
        assert a['build_ms']['weighted'] == b['build_ms']['weighted']
        for name, pair in row['pairs'].items():
            assert pair['workspace_bytes'] == {k: expected[k] for k in (name, 'weighted')}
        if n == cycle.N:
            assert row['previous'] == a['errors']['weighted']
            assert row['plan'] == prior['cases'][0]['plan']
            assert row['projection'] == prior['cases'][0]['projection']
            assert ag.wc.layout(seed) == (32,32,64,48)
        for pair in (a,b):
            assert set(pair) == {'build_ms','workspace_bytes','order','errors','replay',
                                 'warmups','gpu_ms','wall_ms'}
            assert all(len(err['sha256']) == 64 for err in pair['errors'].values())
    results = []
    for control in confirm.CONTROLS:
        cases = []
        for row in data['cases']:
            common = {key: row[key] for key in ('seed','entries','inputs','norm')}
            case = dict(common, **row['pairs'][control])
            if n == cycle.N:
                # The raw sparse driver reports base storage separately from
                # both sets of retained lookup tables. Include each once.
                base = case['workspace_bytes']
                extra = row['projection']['extra_table_bytes'] + row['plan']['extra_table_bytes']
                case['workspace_bytes'] = dict(base, weighted=base['weighted'] + extra)
            cases.append(case)
        trial = dict(data, cases=cases, q=q, t=choice['t'], leaf=choice['leaf'], control=control,
                     candidate='weighted', source_sha256=ag.pins(control))
        trial['summary'] = ag.summarize(trial)
        # Source pins for the full programs were checked above. Reuse the
        # original common validator for each pair with its own grid timings.
        if inputs and control == 'signed':
            import numpy as np
            for case in cases:
                seed = case['seed']
                arrays = ag.schedule.inputs(np, q, count['width'], seed)
                for key, buf in zip('ab', arrays, strict=True):
                    if ag.schedule.digest(buf) != case['inputs'][key]:
                        raise SystemExit(f'Input {key} differs at order {n}, seed {seed}')
                    del buf
        ag.verify(trial)
        results.append(trial)
    return results


def match_replay(data, original):
    """A new card may have new timings. The mathematical experiment must be identical."""
    for row, prior in zip(data['cases'], original['cases'], strict=True):
        assert row['inputs'] == prior['inputs'], f"Changed inputs at seed {row['seed']}"
        for name, pair in row['pairs'].items():
            for key, error in pair['errors'].items():
                assert error['sha256'] == prior['pairs'][name]['errors'][key]['sha256'], (
                    f"Different {key} output at seed {row['seed']}. Exact replay requires "
                    "the same FP32 bytes, even if the FP64 error check passes.")


def detailed(trial):
    """One row per matched round, with separate control and candidate clocks."""
    name = trial['control']
    for case in trial['cases']:
        for j, order in enumerate(case['order']):
            row = dict(n=trial['n'], control=name, seed=case['seed'], round=j+1, first=order[0])
            for clock in ('gpu','wall'):
                times = case[clock+'_ms']
                x, y = times[name][j], times['weighted'][j]
                row.update({clock+'_control_ms':x, clock+'_grid_ms':y, clock+'_saved_pct':100*(1-y/x)})
            yield row


def summarize(trial):
    rows = list(detailed(trial))
    savings = [r['gpu_saved_pct'] for r in rows]
    first = [r['gpu_saved_pct'] for r in rows if r['first'] == 'weighted']
    last = [r['gpu_saved_pct'] for r in rows if r['first'] != 'weighted']
    assert len(first) == len(last) == len(rows)//2
    return dict(card=trial['card'], **ag.summarize(trial), gpu_min_pct=min(savings),
                gpu_max_pct=max(savings), grid_first_pct=median(first), grid_second_pct=median(last))


def csv_bytes(rows):
    buf = io.StringIO()
    out = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
    return buf.getvalue().encode()


def check(folder, orders, *, write=False, archived=False, inputs=False):
    pool, seeds, rounds = [], [], []
    for n in sorted(orders):
        path = folder/f'confirm-{n}.json'
        data = json.loads(path.read_bytes())
        trials = verify(data, n, archived=archived, inputs=inputs)
        if not archived:
            original = json.loads((HERE/path.name).read_bytes())
            verify(original, n, archived=True)
            match_replay(data, original)
        for trial in trials:
            pool.append(dict(source=path.name, **summarize(trial)))
            for case in trial['cases']:
                seeds.append(dict(seed=case['seed'], **summarize(dict(trial, cases=[case]))))
            rounds.extend(detailed(trial))
    for name, rows in zip(TABLES, (pool,seeds,rounds), strict=True):
        target = folder/name
        expected = csv_bytes(rows)
        if write:
            with target.open('xb') as f:
                f.write(expected)
        assert target.read_bytes() == expected, name
    for r in pool:
        print(f"{r['n']} vs {r['control']}: {r['gpu_saved_pct']:.2f}% GPU, "
              f"{r['gpu_wins']}/{r['rounds']} wins, {r['wall_saved_pct']:.2f}% wall")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--card', type=int, default=0)
    parser.add_argument('--orders', nargs='+', type=int, choices=ORDERS, default=ORDERS)
    parser.add_argument('--inputs', action='store_true', help='regenerate streams with NumPy')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', type=Path, help='create a new directory with live results')
    mode.add_argument('--check', type=Path, help='check an existing live results directory')
    mode.add_argument('--export', action='store_true', help='create missing archived CSVs once')
    args = parser.parse_args()
    if not __debug__ or args.card < 0 or len(set(args.orders)) != len(args.orders):
        parser.error('Enable assertions, use distinct orders and a nonnegative card')
    if args.run or args.inputs:
        probe_inputs()
    if args.run:
        args.run.mkdir()
        with TemporaryDirectory(dir=args.run) as tmp:
            for n in args.orders:
                flags = [HERE/'confirm_cycle.py'] if n == cycle.N else [
                    HERE/'confirm.py','--order',str(n),'--cache',Path(tmp)/'bank32']
                subprocess.run([sys.executable,'-B',*flags,'--card',str(args.card),
                                '--output',args.run/f'confirm-{n}.json'], check=True)
    archived = not (args.run or args.check)
    if archived and sorted(args.orders) != list(ORDERS):
        parser.error('Check all three orders for the archived tables')
    check(args.run or args.check or HERE, args.orders, archived=archived,
          write=bool(args.export or args.run), inputs=args.inputs)
    if args.inputs:
        print(f'All {len(args.orders)*2*len(confirm.SEEDS)} input hashes match the recorded streams.')


if __name__ == '__main__':
    main()
