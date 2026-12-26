"""Bind the device experiments to the selectors in harmonic §§16 and 20."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import audit_grid as ag
import shared_bound
import weighted_bound
import cycle_bound

HERE=Path(__file__).resolve().parent


def dense(n):
    """The finite selector, including its possible binary prefix and border."""
    assert 8192<=n<=32764
    price,split,(side,t,u)=next(b for k,b in weighted_bound.finite() if k==n)
    return dict(n=n,split=split,core=side,t=t,m=5 if t%2==0 else 4,leaf=u,ops=price)


def shared(q,w):
    graph = (1,1,1,1) if q==1 else ag.wc.layout(ag.schedule.SEEDS[0])
    a,b,tau,d = graph
    assert q in (1,16) and w>=2048 and w&(w-1)==0
    t = 32 if a+b+d<=tau else 16
    price,control=shared_bound.check_graph(graph,w)
    u=2048//(2*t*t)
    m=ag.wc.weighted(ag.wc.layout(ag.schedule.SEEDS[0]),2048,t)['m']
    return dict(n=q*w,split=w.bit_length()-12,core=2048,t=t,m=m,leaf=u,ops=price),control


def pins():
    modules=(Path(__file__),Path(shared_bound.__file__),Path(weighted_bound.__file__),
             Path(cycle_bound.__file__),HERE/'dense.py')
    return ag.pins('signed') | {p.name:sha256(p.read_bytes()).hexdigest() for p in modules}


def check():
    for q in (1,16):
        choice,best=shared(q,2048)
        print('Shared selector',q,choice)
        for base in ('signed','direct'):
            data=json.loads((HERE/f'main-{q}-{base}.json').read_bytes())
            ag.verify(data)
            count=data['counts']
            assert data['q']==q and data['seeds']==list(ag.schedule.SEEDS)
            assert choice==dict(n=count['n'],split=0,core=count['width'],t=data['t'],
                                m=count['m'],leaf=data['leaf'],ops=count['weighted']['ops'])
            assert best==count['signed']['ops'] and count['depth']==8
            assert [count[k] for k in ('alpha','beta','gamma')]==list(shared_bound.grid(choice['t'],2048)[2:])
            if base=='signed':
                first=data['cases']
            else:
                for a,b in zip(first,data['cases'],strict=True):
                    assert a['inputs']==b['inputs'] and a['errors']['weighted']==b['errors']['weighted']
    plan=dense(10240)
    assert plan==dict(n=10240,split=0,core=10240,t=32,m=5,leaf=5,ops=505508808975)
    print('Dense selector',plan)


if __name__=='__main__':
    if not __debug__:
        sys.exit('Enable assertions')
    check()
