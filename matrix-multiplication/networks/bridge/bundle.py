"""Build or verify the portable source and data archive using the standard library."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
GRID=HERE/'grid'
TARGET=HERE/'selected-grids.pyz'


def files():
    paths={BASE/rel for rel in json.loads((GRID/'m5/w16.json').read_bytes())['source_sha256']
           if rel!='compiled.mm'}
    paths.update((BASE/'cycle_bound.py',BASE/'networks/weighted_bound.py',
                  BASE/'networks/sparse/shared_bound.py',HERE/'metal/m5.json'))
    for folder in (GRID,GRID/'m5',GRID/'excluded',GRID/'traffic',GRID/'m5/traffic',GRID/'leaf10'):
        paths.update(p for p in folder.iterdir() if p.suffix in
                     {'.py','.txt','.json','.csv','.metal','.mm','.cpp','.jsonl'})
    # Fail before replacing the archive if a required prefix record is absent.
    paths.update(GRID/'leaf10'/name for name in ('check.py','prefix.csv','prefix-stages.csv',
                 'prefix-16384.json','prefix-20480.json'))
    paths.update(GRID/'leaf10'/name for name in (
        'confirm.py','confirm_cycle.py','confirmation.py','confirm.csv','confirm-seeds.csv',
        'confirm-rounds.csv','confirm-16384.json','confirm-20480.json','confirm-32768.json'))
    yield '__main__.py',HERE/'entry.py'
    for p in sorted(paths):
        yield p.relative_to(BASE).as_posix(),p


def archive():
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        for name,p in files():
            z.writestr(zipfile.ZipInfo(name),p.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    if not __debug__:
        sys.exit('Enable assertions')
    checksum=TARGET.with_suffix('.pyz.sha256')
    if args.write:
        TARGET.write_bytes(archive())
    digest=f'{sha256(TARGET.read_bytes()).hexdigest()}  {TARGET.name}\n'
    if args.write:
        checksum.write_text(digest,encoding='ascii')
    if checksum.read_text(encoding='ascii')!=digest:
        sys.exit('Checksum differs from selected-grids.pyz')
    with zipfile.ZipFile(TARGET) as z:
        assert z.namelist()==[n for n,_ in files()]
        for name,p in files():
            assert z.read(name)==p.read_bytes(),name
    subprocess.run([sys.executable,'-B','-S',TARGET],check=True,cwd=HERE)
