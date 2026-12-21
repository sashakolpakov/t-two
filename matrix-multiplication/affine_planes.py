"""Pack a free-origin order-16 LITA tensor by translations of affine planes.

The 8 ordinary labels are a torsor for the additive group of F_8. Each
direction has two affine planes, 2 matched edges and 4 ordinary triangles
in each plane. One batch includes both matching paths and their triangles
through the extra vertex. The two final batches hold boundary terms.
"""
from functools import cache
from itertools import combinations
from dataclasses import dataclass
from collections import Counter

from shear_potential import axis
from weighted_lita import Tape


def alpha(d):
    """Multiply by X modulo X^3+X+1 on three-bit polynomials."""
    return (d<<1) ^ (11 if d&4 else 0)


def planes():
    for d in range(1,8):
        e = alpha(d)
        span = {0,d,e,d^e}
        assert len(span)==4
        for points in (span,set(range(8))-span):
            verts = sorted(points)
            edges = [(i,i^d) for i in verts if i<(i^d)]
            assert len(edges)==2
            yield verts,edges


def incident_planes():
    """Assign two incident edges to each plane, covering K8 exactly once."""
    hinges = ("102","475","406","317","035","214","437",
              "265","051","236","076","245","527","164")
    for (vertices,_),word in zip(planes(),hinges,strict=True):
        i,j,k = map(int,word)
        assert len({i,j,k})==3 and {i,j,k}<=set(vertices)
        yield vertices,[tuple(sorted(e)) for e in ((i,j),(j,k))]


def batches(layout="incident"):
    order = []
    triangles = list(combinations(range(9),3))
    pairs = list(combinations(range(8),2))
    assert layout in ("incident","planes","contiguous")
    for vertices,edges in incident_planes() if layout=="incident" else planes():
        keys = list(combinations(vertices,3))+[p+(8,) for p in edges]
        group = []
        for triple in keys:
            start = 16*triangles.index(triple)
            group.extend(range(start,start+16))
        for edge in edges:
            start = 1344+24*pairs.index(edge)
            group.extend(range(start,start+24))
        order.append(group)
    order.extend([list(range(2016,2120)),list(range(2120,2234))])
    assert list(map(len,order))==14*[144]+[104,114]
    assert sorted(sum(order,[]))==list(range(2234))
    if layout=="contiguous":
        start = 0
        for i,group in enumerate(order):
            order[i] = list(range(start,start+len(group)))
            start += len(group)
    return order


def extract(tape,stop,targets):
    """Restrict a signed linear DAG to the ancestors of targets after a cut."""
    stack = list(map(abs,targets))
    args,used = set(),set()
    while stack:
        i = stack.pop()
        if i<=stop:
            args.add(i)
        elif i not in used:
            used.add(i)
            x,y,_ = tape.gates[i-tape.n-1]
            stack.append(abs(x))
            if y:
                stack.append(abs(y))
    args = sorted(args)
    sub = Tape(len(args))
    wires = {i:j+1 for j,i in enumerate(args)}
    def ref(i):
        return wires[i] if i>0 else -wires[-i]
    for i in sorted(used):
        x,y,c = tape.gates[i-tape.n-1]
        wires[i] = sub.add(ref(x),ref(y)) if y else sub.scale(ref(x),c)
    sub.outputs = list(map(ref,targets))
    return args,sub


@dataclass
class Layer:
    front: Tape
    groups: list
    full: Tape


@cache
def layer(slot,layout="incident"):
    full = axis(16,slot,pin=False,narrow=True)
    stop = full.n+sum(sum(full.totals[key]) for key in ("ordinary inputs","border","margins"))
    cuts = [extract(full,stop,[full.outputs[i] for i in group])
            for group in batches(layout)]
    live = sorted(set().union(*(set(args) for args,_ in cuts)))
    assert len(live)==327
    inputs,front = extract(full,full.n,live)
    assert inputs==list(range(1,257))
    pos = {k:i for i,k in enumerate(live)}
    return Layer(front,[([pos[i] for i in keys],sub) for keys,sub in cuts],full)


def prices(layout="incident"):
    widths,forward = [],[]
    for slot in range(3):
        item = layer(slot,layout)
        assert item.front.n==256
        widths.append([sub.n for _,sub in item.groups])
        forward.append(len(item.front.gates)+sum(len(sub.gates) for _,sub in item.groups))
    # Each reverse group produces one value per live input. The first
    # write is free. Subsequent writes add. Cut dimensions telescope.
    total_maps = sum(forward)+2234-256
    words = 3*(256+327)+3*2234+sum(widths[0])+sum(widths[1])+2*sum(widths[2])-327
    return dict(forward=forward,widths=widths,linear=total_maps,map_words=words)


def check():
    ps = list(planes())
    assert Counter(t for p,_ in ps for t in combinations(p,3))==Counter(combinations(range(8),3))
    assert Counter(t for _,e in ps for t in e)==Counter(combinations(range(8),2))
    geometry = {(tuple(p),tuple(e)) for p,e in ps}
    for a in range(8):
        moved = {(tuple(sorted(x^a for x in p)),
                  tuple(sorted(tuple(sorted((i^a,j^a))) for i,j in e))) for p,e in ps}
        assert moved==geometry
    assert Counter(t for _,e in incident_planes() for t in e)==Counter(combinations(range(8),2))
    for control in ("incident","planes","contiguous"):
        price = prices(control)
        print(control,price["linear"],price["map_words"],
              [sum(w) for w in price["widths"]])
        assert price["map_words"]==dict(incident=13268,planes=13940,contiguous=14640)[control]
        if control=="incident":
            assert price["widths"]==[[84]*14+[55,55]]*3
        for slot in range(3):
            item = layer(slot,control)
            # Two exact evaluations are layout smoke tests.
            for q in (23,59):
                x = [(i*q*i+5*i+q)%89-44 for i in range(256)]
                p = item.front.apply(x)
                z = [None]*2234
                b = [(i*q+3)%17-8 for i in range(2234)]
                accum = [0]*327
                for group,(keys,sub) in zip(batches(control),item.groups,strict=True):
                    entries = sub.apply([p[i] for i in keys])
                    for i,v in zip(group,entries,strict=True):
                        z[i] = v
                    vals = sub.transpose([b[i] for i in group])
                    for i,v in zip(keys,vals,strict=True):
                        accum[i] += v
                assert z==list(item.full.apply(x))
                assert item.front.transpose(accum)==item.full.transpose(b)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    check()
