"""Exercise the exact download in a clean directory with no site packages or GPU."""
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
APP = 't-two-repro.pyz'
GRID = ROOT/'bridge/grid/leaf10'


class Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = tempfile.TemporaryDirectory(prefix='.release-', dir=ROOT)
        cls.addClassCleanup(stage.cleanup)
        cls.work = Path(stage.name)
        shutil.copyfile(ROOT/APP, cls.work/APP)

    def invoke(self, *args, success=True):
        env = dict(os.environ, PYTHONPATH='', PYTHONNOUSERSITE='1', TMPDIR=str(self.work))
        call = subprocess.run([sys.executable, '-B', '-S', *args], cwd=self.work, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(call.returncode == 0, success, call.stdout[-1600:])
        return call.stdout

    def test_release(self):
        digest = (ROOT/(APP+'.sha256')).read_text().split()[0]
        self.assertEqual(digest, sha256((self.work/APP).read_bytes()).hexdigest())
        with ZipFile(self.work/APP) as z:
            self.assertEqual(z.read('__main__.py'), (ROOT/'repro/launcher.py').read_bytes())
            self.assertEqual(z.read('README.md'), (ROOT/'repro/README.md').read_bytes())
            self.assertEqual(z.read('selected-grids.pyz'), (ROOT/'bridge/selected-grids.pyz').read_bytes())
        self.invoke(APP, 'verify', '--output', 'tables')
        self.invoke(APP, 'verify', '--output', 'tables', success=False)
        tables = self.work/'tables'
        selected = tables/'selected'
        for name in ('confirm.csv','confirm-seeds.csv','confirm-rounds.csv',
                     'confirm-16384.json','confirm-20480.json','confirm-32768.json'):
            self.assertEqual((selected/name).read_bytes(), (GRID/name).read_bytes())
        for name in ('tiled-events.json','tiled-pairs.csv','tiled-stages.csv'):
            path = ROOT/'repro/runs/tiled'
            if name.endswith('.csv'):
                path /= 'tables'
            self.assertEqual((tables/'selected-ssh'/name).read_bytes(), (path/name).read_bytes())
        runs = ROOT/'repro/runs'
        for record in (runs/'confirm-ssh').glob('confirm*'):
            self.assertEqual(record.read_bytes(), (tables/'confirm-ssh'/record.name).read_bytes())
        for session in ('metal-check', 'metal-final'):
            self.assertEqual((runs/session/'summary.csv').read_bytes(), (tables/(session+'.csv')).read_bytes())
        self.assertEqual((runs/'latest-hs2.csv').read_bytes(), (tables/'latest-hs2.csv').read_bytes())
        reader = tables/'selected-grids.pyz'
        for suite in ('prefix', 'confirm'):
            self.invoke(reader, '--check', suite, '--results', selected)
        command = (reader, '--check', 'confirm', '--results', selected)
        target = selected/'confirm-20480.json'
        original = target.read_bytes()
        for change in ('digest', 'order', 'timing', 'nonfinite', 'carrier', 'seed', 'clock', 'memory'):
            with self.subTest(change=change):
                d = json.loads(original)
                c = d['cases'][0]
                pair = c['pairs']['direct']
                if change == 'digest':
                    # Even internally consistent pre/post errors must match the original.
                    for field in ('errors','replay'):
                        pair[field]['direct']['sha256'] = '0'*64
                elif change == 'order':
                    pair['order'][0].reverse()
                elif change == 'timing':
                    pair['gpu_ms']['weighted'][0] += 1
                elif change == 'nonfinite':
                    pair['wall_ms']['weighted'][0] = float('nan')
                elif change == 'carrier':
                    d['choice']['m'] += 1
                elif change == 'memory':
                    pair['workspace_bytes']['weighted'] -= 1
                elif change == 'seed':
                    c['seed'] = 20261222
                else:
                    pair['wall_ms']['direct'].pop()
                target.write_text(json.dumps(d))
                self.invoke(*command, success=False)
        target.write_bytes(original)
        self.invoke(*command)

    def test_published_results(self):
        """Match all headline timings and both independent controls to the checked tables."""
        readme = (ROOT.parents[1]/'README.md').read_text()
        with (GRID/'confirm.csv').open(newline='') as f:
            rows = {(int(r['n']), r['control']): r for r in csv.DictReader(f)}
        self.assertEqual(len(rows), 6)
        for n in (16384, 20480, 32768):
            tree, direct = rows[n,'signed'], rows[n,'direct']
            label = 'Cycle' if n == 32768 else 'Dense'
            ratio = 1 - float(direct['gpu_saved_pct'])/100
            line = (f'| {label} | {n:,} | {float(tree["gpu_control_ms"]):,.2f} | '
                    f'{float(tree["gpu_candidate_ms"]):,.2f} | {float(tree["gpu_saved_pct"]):.2f}% | '
                    f'{float(direct["gpu_control_ms"]):,.2f} | {float(direct["gpu_candidate_ms"]):,.2f} | '
                    f'{ratio:.2f}× |')
            self.assertIn(line, readme)
        with (GRID/'confirm-rounds.csv').open(newline='') as f:
            rounds = list(csv.DictReader(f))
        self.assertEqual(len(rounds), 72)
        for (n, name), row in rows.items():
            group = [r for r in rounds if int(r['n']) == n and r['control'] == name]
            self.assertEqual(len(group), 12)
            if n == 32768:
                self.assertEqual(int(row['candidate_workspace']), 30825217104 + 671802644 + 192109672)
            for seed in ('64001','64002','64003'):
                order = [r['first'] for r in group if r['seed'] == seed]
                self.assertCountEqual(order, [name, 'weighted']*2)
            wins = sum(float(r['gpu_grid_ms']) < float(r['gpu_control_ms']) for r in group)
            self.assertEqual(wins, int(row['gpu_wins']))

    def test_manuscript_tables(self):
        """Match whole manuscript rows so that a number in an old session cannot pass."""
        paper = (ROOT.parents[1]/'manuscript/harmonic.tex').read_text()
        lines = [' '.join(line.split()) for line in paper.splitlines() if '&' in line]
        runs = ROOT/'repro/runs'

        def records(path):
            with path.open(newline='') as f:
                return list(csv.DictReader(f))

        def pct(row, key):
            return '$' + format(float(row[key]), '.2f') + r'\%$'

        def timings(row, first, second):
            return [format(float(row[k]), '.2f') for k in (first,second)] + [
                pct(row,'gpu_saved_pct'), pct(row,'wall_saved_pct'),
                f"{row['gpu_wins']}/{row['rounds']}"]

        def check_line(values):
            line = ' & '.join(values) + r'\\'
            self.assertEqual(lines.count(' '.join(line.split())), 1, line)

        hs2 = records(runs/'latest-hs2.csv')
        self.assertEqual(len(hs2),12)
        self.assertEqual(sum(int(row['rounds']) for row in hs2),200)
        for row in hs2:
            product = row['product']
            values = [row['device'], f"{int(row['order']):,}", '$GG$ D2'] if product == 'GG' else [
                '', '', f'${product}$']
            check_line(values + timings(row, 'gpu_candidate_ms', 'gpu_control_ms'))

        abstract = paper.split(r'\end{abstract}')[0]
        for folder, session in ((GRID,'Fresh'), (runs/'confirm-ssh','SSH')):
            comparisons = records(folder/'confirm.csv')
            self.assertEqual(len(comparisons),6 if session == 'Fresh' else 2)
            for row in comparisons:
                tree = row['control'] == 'signed'
                n = int(row['n'])
                if n == 32768:
                    prefix = [session if tree else '',
                              'Tree' if tree else 'Paths']
                else:
                    prefix = [f"{n:,}" if tree else '', 'Tree' if tree else 'cuBLAS',
                              pct(row,'ops_saved_pct')]
                check_line(prefix + timings(row,'gpu_control_ms','gpu_candidate_ms'))
                if tree and session == 'Fresh':
                    self.assertIn(pct(row,'gpu_saved_pct').strip('$'), abstract)

    def test_cli(self):
        for flags in [('--output','results'), ('--suite','confirm'), ('--gpu','0'), ('--dry-run',)]:
            self.invoke(APP, 'inputs', *flags, success=False)
        for flags in [('--orders','16384','16384'),('--orders','8192'),('--seed','64001'),('--gpu','-1')]:
            self.invoke(APP, 'cuda', '--suite', 'confirm', '--dry-run', *flags, success=False)
        msg = self.invoke(APP, 'cuda', '--suite', 'confirm', '--dry-run', '--orders', '16384', '32768')
        self.assertIn('16384, 32768', msg)


if __name__ == '__main__':
    unittest.main()
