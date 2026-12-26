"""Overlap the ordered adjoints with two streams of tuned D2 products."""
import argparse
import json
import sys
from pathlib import Path
import tiles
import overlap
import pairs
from statistics import median
from hashlib import sha256

HERE=tiles.HERE


def source_ids():
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__),HERE/"overlap.py",HERE.parent/"leaf_tune/paired.py")}


def run():
    from paired import LeafLibrary
    import timing
    from timing import cp
    raw,plan,kernels,counts=tiles.read()
    meta=timing.guard(24)
    pool,arrays,front,old,finish=tiles.setup(cp,raw,plan)
    algos=[pairs.ALGO]*2
    methods,stages,cleanup=pairs.make(cp,plan,raw,arrays,pool,front,old,finish,kernels,counts,
                                      'pack',64,84,algos)
    lib=LeafLibrary()
    concurrent=overlap.plan(cp,lib,arrays,84,counts,old[2],2,True)
    previous=methods['d2']
    stages={'front':stages['front'],'prepare':stages['prepare'],'multiply_and_recover':concurrent,
            'finish':finish}
    methods['d2']=tiles.sequence(stages.values())
    meta.update(n=tiles.N,sources=pairs.pins(raw),weave=source_ids(),mode='pack',block=64,
                chunk=84,streams=2,algorithms=algos,extra_bytes=sum(t.nbytes for t in arrays[-3:]),cases=[])
    for seed in pairs.SEEDS:
        case=pairs.trial(cp,timing,arrays,methods,stages,seed)
        # Extra comparison, outside timing. The last profile ended with the candidate.
        saved=arrays[2].copy()
        arrays[2].fill(cp.nan)
        previous()
        assert bool(cp.array_equal(saved.view('u4'),arrays[2].view('u4')))
        case['identical_to_serial']=True
        meta['cases'].append(case)
    lib.close()
    cleanup()
    return meta


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--output',type=Path)
    g.add_argument('--check',type=Path)
    args=p.parse_args()
    if not __debug__ or (args.output and args.output.exists()):
        p.error("enable assertions and use new output paths")
    if args.output:
        data=run()
        with args.output.open('x') as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write('\n')
    else:
        data=json.loads(args.check.read_bytes())
    assert data['weave']==source_ids()
    assert data['streams']==2 and data['chunk']==84 and data['block']==64
    assert all(c['identical_to_serial'] for c in data['cases'])
    pairs.audit(data)
