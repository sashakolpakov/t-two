"""Persist the original map tables once per digit length, with content checks."""
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import dense
import selected


def create(root,t):
    import numpy as np
    import stream
    m={16:3,32:5}[t]
    start=perf_counter()
    root.mkdir()
    p=dense.plan(np,stream,t,m)
    timing=1000*(perf_counter()-start)
    arrays={}
    def keep(ar):
        if ar is None:
            return None
        file=f'{len(arrays)}.npy'
        np.save(root/file,ar,allow_pickle=False)
        arrays[file]=sha256(memoryview(ar).cast('B')).hexdigest()
        return file
    desc={k:p[k] for k in ('maps','q','t','sizes')}
    desc.update(m=m,plan_ms=timing,source=selected.pins())
    for k in ('meta','live','cols'):
        desc[k]=keep(p[k])
    for k in ('coords','lookups'):
        desc[k]=list(map(keep,p[k]))
    desc['layers']=[[(int(v.n),keep(v.ptr),keep(v.col),keep(v.scale)) for v in slot] for slot in p['layers']]
    desc['sha']=arrays
    (root/'meta.json').write_text(json.dumps(desc,sort_keys=True))
    print('Saved',root,'in',perf_counter()-start,'seconds',flush=True)


def read(root):
    import numpy as np
    import stream
    p=json.loads((root/'meta.json').read_bytes())
    assert p['source']==selected.pins()
    def load(file):
        if file is None:
            return None
        ar=np.load(root/file,allow_pickle=False,mmap_mode='r')
        assert sha256(memoryview(ar).cast('B')).hexdigest()==p['sha'][file]
        return ar
    for k in ('meta','live','cols'):
        p[k]=load(p[k])
    for k in ('coords','lookups'):
        p[k]=list(map(load,p[k]))
    p['layers']=[[stream.Map(n,load(a),load(b),load(c)) for n,a,b,c in slot] for slot in p['layers']]
    return p


if __name__=='__main__':
    import argparse
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('t',type=int,choices=(16,32))
    arg.add_argument('output',type=Path)
    args=arg.parse_args()
    if not __debug__:
        arg.error('Enable assertions')
    create(args.output,args.t)
