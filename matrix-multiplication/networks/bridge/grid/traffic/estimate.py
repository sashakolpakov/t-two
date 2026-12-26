"""Score a schedule from arithmetic and FP32 source references, without GPU counters."""
import argparse
import csv
from math import isfinite
from pathlib import Path

HERE=Path(__file__).resolve().parent


def parameters():
    with (HERE/'conversion.csv').open() as f:
        factors={r['method']:float(r['k']) for r in csv.DictReader(f) if r['method']!='all'}
    with (HERE/'scores.csv').open() as f:
        primary=next(r for r in csv.DictReader(f) if r['model']=='CD')
    return factors,float(primary['ps_C']),float(primary['ps_D'])


def estimate(method,ops,logical_bytes):
    """Full-fit estimates for the studied A6000 schedules, reported in bytes and ms."""
    factors,a,b=parameters()
    if not (isfinite(ops) and ops>0 and isfinite(logical_bytes) and logical_bytes>0):
        raise ValueError('Expected positive finite operation and byte counts')
    volume=factors[method]*logical_bytes
    return volume,(a*ops+b*volume)/1e9


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('method',choices=sorted(parameters()[0]))
    p.add_argument('ops',type=int,help='useful operations per call')
    p.add_argument('logical_bytes',type=int,help='FP32 source bytes per call')
    args=p.parse_args()
    d,t=estimate(args.method,args.ops,args.logical_bytes)
    print(f'A6000 full-fit estimate: {d/2**30:.2f} GiB DRAM, {t:.2f} ms')
