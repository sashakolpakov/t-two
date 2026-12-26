"""Verify the selected carriers or run them on the current machine."""
import argparse
import json
import shutil
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


PREFIX_ORDERS = (16384, 20480)
CONFIRM_ORDERS = (*PREFIX_ORDERS, 32768)
SUITES = {'prefix': ('leaf10/check.py', PREFIX_ORDERS),
          'confirm': ('leaf10/confirmation.py', CONFIRM_ORDERS)}
CYCLES = {'projection': ('cycle', 'traffic/project_cycle.py', 'traffic/check_cycle.py'),
          'tiled': ('tiled', 'traffic/tiled_cycle.py', 'traffic/tiled_check.py')}


def export(grid,output):
    """Copy the verified evidence to a fresh directory without a checkout."""
    output.mkdir()
    for folder in (grid,grid/'traffic',grid/'m5'):
        for path in sorted(folder.glob('*.csv')):
            filename=('m5-' if folder==grid/'m5' else '')+path.name
            shutil.copyfile(path,output/filename)
    for name,_,_ in CYCLES.values():
        for kind in ('events','counters'):
            path=grid/'traffic'/f'{name}-{kind}.json'
            shutil.copyfile(path,output/path.name)
    for name in ('prefix.csv', 'prefix-stages.csv', *(f'prefix-{n}.json' for n in PREFIX_ORDERS)):
        shutil.copyfile(grid/'leaf10'/name,output/name)
    for name in ('confirm.csv', 'confirm-seeds.csv', 'confirm-rounds.csv',
                 *(f'confirm-{n}.json' for n in CONFIRM_ORDERS)):
        shutil.copyfile(grid/'leaf10'/name, output/name)
    print('Exported checked tables and records to',output)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    action=p.add_mutually_exclusive_group()
    action.add_argument('--inputs',action='store_true',help='regenerate confirmation inputs with NumPy on CPU')
    action.add_argument('--check',choices=(*CYCLES,*SUITES),help='verify a separate timing run offline')
    p.add_argument('--results', type=Path, help='existing directory for --check prefix or --check confirm')
    action.add_argument('--run',choices=['single','cycle','dense','m5','sweep','joins','joins-cycle','m5-shuffle','stages','traffic','m5-probe',
                                    'projection','projection-traffic','tiled','tiled-traffic',*SUITES])
    sweep_orders=(2048,8192,10240,12288,14336,16384,20480)
    p.add_argument('--orders',type=int,nargs='+',choices=(*sweep_orders,32768),
                   help='subset of sweep, traffic, prefix or confirmation orders')
    p.add_argument('--output',type=Path,help='new directory for verified tables or a live run')
    p.add_argument('--card',type=int,default=0,help='CUDA device index')
    p.add_argument('--events',type=Path,help='timing JSON for --check or a live cycle counter replay')
    p.add_argument('--counters',type=Path,help='optional counter JSON for --check')
    args=p.parse_args()
    profile=args.run in ('projection-traffic','tiled-traffic')
    if args.inputs and (args.output or args.orders or args.card):
        p.error('Use --inputs alone to check every confirmation input on CPU')
    if bool(args.results) != (args.check in SUITES) or (args.results and args.output):
        p.error('Check prefix and confirm with --results, without --output')
    if bool(args.events)!=bool(args.check in CYCLES or profile) or args.counters and args.check not in CYCLES:
        p.error('Use --events with --check or a cycle counter replay, and --counters only with --check')
    if not __debug__ or sys.version_info<(3,11) or args.card<0:
        p.error('Use Python 3.11+ with assertions and a nonnegative card index')
    if args.run and not args.output:
        p.error('Choose a new output directory with --output')
    if profile:
        try:
            card=json.loads(args.events.read_bytes())['card']
        except (OSError,ValueError,KeyError,TypeError) as err:
            p.error(f'Invalid timing record {args.events} ({err})')
        if str(args.card)!=str(card):
            p.error(f'Timing used card {card}. Repeat with --card {card}.')
    if args.orders:
        mode = args.run or args.check
        allowed = {'sweep': sweep_orders, 'traffic': (*sweep_orders,32768),
                   **{name: spec[1] for name, spec in SUITES.items()}}
        if mode not in allowed or len(args.orders)!=len(set(args.orders)):
            p.error('Use distinct orders for sweep, traffic, prefix or confirm')
        if not set(args.orders).issubset(allowed[mode]):
            p.error(f'Choose {mode} orders from {allowed[mode]}')
    if args.output and (args.output.exists() or args.output.is_symlink()):
        p.error('Choose a fresh output directory')
    with TemporaryDirectory(prefix='selected-',dir=Path.cwd()) as tmp:
        with ZipFile(sys.argv[0]) as z:
            z.extractall(tmp)
        grid=Path(tmp)/'networks/bridge/grid'
        def launch(script,*arguments,live=False,capture=False):
            command=[sys.executable,'-B']+([] if live else ['-S'])
            proc=subprocess.run([*command,grid/script,*arguments],check=True,
                                stdout=subprocess.PIPE if capture else None)
            return proc.stdout
        if args.inputs:
            launch('leaf10/confirmation.py','--inputs',live=True)
            return
        if args.check in SUITES:
            script, orders = SUITES[args.check]
            launch(script, '--check', args.results.resolve(), '--orders', *map(str, args.orders or orders))
            return
        if args.check:
            flags=['--events',args.events]
            if args.counters:
                flags.extend(['--counters',args.counters])
            if args.output:
                flags.extend(['--output',args.output])
            launch(CYCLES[args.check][2],*flags)
            return
        launch('leaf10/check.py')
        launch('leaf10/confirmation.py')
        launch('replay.py')
        launch('test_selection.py')
        if launch('m5/audit_w16.py',capture=True)!=(grid/'m5/summary.csv').read_bytes():
            raise SystemExit('M5 summary mismatch')
        if launch('m5/audit_shuffle.py',capture=True)!=(grid/'m5/shuffle.csv').read_bytes():
            raise SystemExit('M5 sharing summary mismatch')
        if launch('sweep.py',capture=True)!=(grid/'sweep.csv').read_bytes():
            raise SystemExit('Sweep summary mismatch')
        if launch('access.py',capture=True)!=(grid/'access.csv').read_bytes():
            raise SystemExit('Data reference count mismatch')
        launch('stages.py')
        launch('traffic/calibrate.py')
        launch('traffic/check_cycle.py')
        launch('traffic/tiled_check.py')
        launch('m5/traffic/probe.py',capture=True)
        print('Verified 36 original pairs, 6 fresh-seed comparisons, stage profiles, A6000 traffic and the M5 probe.',flush=True)
        if not args.run:
            if args.output:
                export(grid,args.output)
            return
        os.environ['CUDA_VISIBLE_DEVICES']=str(args.card)
        if args.run=='confirm':
            launch('leaf10/confirmation.py', '--run', args.output.resolve(), '--card', str(args.card),
                   '--orders', *map(str, args.orders or CONFIRM_ORDERS), live=True)
        elif args.run=='prefix':
            launch('leaf10/check.py','--run','--card',str(args.card),
                   '--orders',*map(str,args.orders or PREFIX_ORDERS),
                   '--output',args.output.resolve(),live=True)
        elif args.run=='m5-probe':
            args.output.mkdir()
            launch('m5/traffic/probe.py','--run',args.output/'probe.json',live=True)
        elif args.run in ('projection','projection-traffic','tiled','tiled-traffic'):
            name,runner,check=CYCLES[args.run.removesuffix('-traffic')]
            events=args.events or args.output/f'{name}-events.json'
            flags=['--events',events]
            if profile:
                launch(check,*flags)
            args.output.mkdir()
            if profile:
                counters=args.output/f'{name}-counters.json'
                launch(runner,'--profile','--output',counters,live=True)
                flags.extend(['--counters',counters])
            else:
                launch(runner,'--output',events,live=True)
            launch(check,*flags,'--output',args.output/'tables')
        elif args.run=='traffic':
            args.output.mkdir()
            orders=args.orders or (*sweep_orders,32768)
            cases=['sanity']
            for t in sorted({16 if n==2048 else 32 for n in orders if n!=32768}):
                launch('plan_bank.py',str(t),Path(tmp)/f'bank{t}',live=True)
            if 2048 in orders:
                cases.append('single')
            if 32768 in orders:
                cases.append('cycle')
            cases.extend(str(n) for n in orders if n!=32768)
            path=args.output/'counters.jsonl'
            with path.open('xb') as f:
                subprocess.run([sys.executable,'-B',grid/'traffic/capture.py',*cases,
                                '--cache',tmp],stdout=f,check=True)
            launch('traffic/calibrate.py','--replay',path,'--output',args.output/'tables')
        elif args.run=='sweep':
            args.output.mkdir()
            orders=args.orders or sweep_orders
            launch('higher.py',*map(str,orders),'--cache',tmp,'--output',args.output,
                   '--variants','higher','pairedfusion',live=True)
        elif args.run in ('joins','joins-cycle'):
            args.output.mkdir()
            q='1' if args.run=='joins' else '16'
            for name in ('signed','direct'):
                launch('sparse_fused.py','--q',q,'--control',name,'--output',
                       args.output/f'fused-{q}-{name}.json',live=True)
            launch('shared_pair.py','--q',q,'--output',args.output/f'both-{q}.json',live=True)
        elif args.run=='stages':
            args.output.mkdir()
            for q in ('1','16'):
                launch('stages.py','--run',q,'--output',args.output/f'stages-{q}.json',live=True)
        elif args.run=='m5-shuffle':
            args.output.mkdir()
            launch('m5/measure_shuffle.py','--output',args.output/'shuffle.json',live=True)
            launch('m5/pair_shuffle.py','--output',args.output/'pair-shuffle.json',live=True)
        elif args.run=='m5':
            args.output.mkdir()
            launch('m5/measure_w16.py','--output',args.output/'w16.json',live=True)
        elif args.run:
            launch('replay.py','--run',args.run,'--output',args.output,'--card',str(args.card),live=True)


if __name__=='__main__':
    try:
        main()
    except subprocess.CalledProcessError as exc:
        # The child reports its own errors, including input-stream mismatches.
        sys.exit(exc.returncode)
