"""Reject substitutions even under the same arithmetic claim."""
from copy import deepcopy
import json
from replay import HERE, require_choice, selected


def expect_rejection(data,job,control,label):
    try:
        require_choice(data,job,control)
    except AssertionError:
        print('Rejected',label)
    else:
        raise AssertionError(f'unchecked substitution {label}')


def main():
    base=json.loads((HERE/'selected-10240.json').read_bytes())
    require_choice(base,'dense','signed')
    for key,new in [('m',3),('split',1),('t',16),('leaf',10),('core',5120)]:
        altered=deepcopy(base)
        altered['choice'][key]=new
        expect_rejection(altered,'dense','signed','dense '+key)
    altered=deepcopy(base)
    alt=json.loads((HERE/'excluded/prefix-10240.json').read_bytes())
    price=alt['ops']['weighted']
    assert price*10000<7527*alt['ops']['signed']
    altered['choice'].update(t=16,m=3,leaf=10,core=5120,split=1,ops=price)
    altered['counts']['weighted']['ops']=price
    expect_rejection(altered,'dense','signed','excluded grid with enough arithmetic saving')
    cycle=json.loads((HERE/'main-16-signed.json').read_bytes())
    require_choice(cycle,'cycle','signed')
    for key,new in [('m',5),('depth',1),('paths',63),('outputs',47),('alpha',37839562)]:
        altered=deepcopy(cycle)
        altered['counts'][key]=new
        expect_rejection(altered,'cycle','signed','shared '+key)
    expect_rejection(cycle,'single','signed','one block in place of the cycle')
    changed=deepcopy(cycle)
    changed['source_sha256']['networks/bridge/grid/stream.py']='0'*64
    expect_rejection(changed,'cycle','signed','changed map generator')
    # The cheaper uncut plan at width 4096 cannot replace the selected prefix.
    spec,_=selected.shared(16,4096)
    assert spec['split']==1 and spec['t']==16 and spec['ops']==2312505522944


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    main()
