"""Replay one or all NVIDIA experiments. Run on a GPU host with the exports ready."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('export',type=Path,help='directory containing the generated plan and scaled folders')
    p.add_argument('output',type=Path,help='new or empty output directory')
    p.add_argument('--suite',choices=('six','mean','large','protect','control','signs','all'),default='all')
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--seed',type=int)
    args=p.parse_args()
    selected=[]
    for record in sorted((here/'results').glob('*.json')):
        d=json.loads(record.read_text())
        name=record.name.split('-')[0]
        if args.suite not in (name,'all') or args.seed is not None and args.seed!=d['seed']:
            continue
        path=args.output.resolve()/record.name.replace('-gpu'+d['gpu']+'.json','-gpu'+str(args.gpu)+'.json')
        if path.exists():
            raise FileExistsError(path)
        cwd=args.export.resolve()
        if name=='six':
            cwd=here
        elif d['n']!=10240:
            cwd=cwd/str(d['n'])
        script=here/({'six':'six_gpu','mean':'mean_gpu'}.get(name,name)+'.py')
        cmd=[sys.executable,'-B','-u',str(script)]
        if name=='six':
            cmd.extend([str(d['t']),str(d['k'])])
        cmd.extend([str(d['seed']),str(path),'--kind',d['kind'],'--rounds',str(len(d['order']))])
        selected.append((cmd,cwd))
    if not selected:
        p.error('no matching record')
    args.output.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(args.gpu))
    for cmd,cwd in selected:
        print(' '.join(cmd),flush=True)
        subprocess.run(cmd,cwd=cwd,env=env,check=True)


if __name__=='__main__':
    main()
