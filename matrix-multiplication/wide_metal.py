"""Emit wide free-origin LITA maps with the permutation at the shared input."""
from functools import cache
from itertools import combinations
from math import comb
import re

from affine_planes import axis, extract, Layer
from plane_metal import Float
from register_leaf import kernel
import larger_groups


def batches(d):
    # A closing edge is a triangle through d. Each ordinary path piece
    # contains both orientations. Keep the center in the final batch.
    triangles = {t:16*j for j,t in enumerate(combinations(range(d+1),3))}
    edges = {e:16*len(triangles)+24*j for j,e in enumerate(combinations(range(d),2))}
    stop = 16*len(triangles)+24*len(edges)
    groups = []
    for a,b,c in larger_groups.interior(d):
        ids = [triangles[t]+h for t in [*a,*(e+(d,) for e in b)] for h in range(16)]
        ids.extend(edges[e]+h for e in c for h in range(24))
        groups.append(ids)
    cut = stop + 26*((d+1)//2)
    end = stop + 26*d+10
    groups += [list(range(stop,cut)),list(range(cut,end))]
    assert sorted(sum(groups,[]))==list(range(end))
    assert end==16*comb(d+1,3)+12*d*(d-1)+26*d+10
    assert max(map(len,groups))<=160 and min(map(len,groups))>0
    return groups


def split(d,slot,groups):
    t = axis(2*d,slot,pin=False,narrow=True)
    at = t.n+sum(sum(t.totals[p]) for p in ("ordinary inputs","border","margins"))
    specs = [extract(t,at,[t.outputs[i] for i in g]) for g in groups]
    wires = sorted(set.union(*(set(keys) for keys,_ in specs)))
    assert len(wires)==4*d*(d-1)+12*d+7
    inputs,front = extract(t,t.n,wires)
    assert inputs==list(range(1,t.n+1))
    pos = {w:i for i,w in enumerate(wires)}
    return Layer(front,[([pos[w] for w in keys],sub) for keys,sub in specs],t)


@cache
def cut(d):
    groups = batches(d)
    layers = [split(d,s,groups) for s in range(3)]
    live = len(layers[0].front.outputs)
    widths = [[len(keys) for keys,_ in t.groups] for t in layers]
    assert widths[0]==widths[1]==widths[2]
    forward = [len(t.front.gates)+sum(len(v.gates) for _,v in t.groups) for t in layers]
    return groups,layers,live,widths[0],forward


def stream(lines,d,ahead=8):
    """Visit diagonal entries, then off-diagonal blocks in row order.
    Issue loads ahead of their original consumers without changing sums."""
    order = [f"u{(d*a+i)*2*d+d*b+j}" for diag in (True,False)
             for i in range(d) for j in range(d) if (i==j)==diag
             for a in range(2) for b in range(2)]
    rank = {key:i for i,key in enumerate(order)}
    groups = [[] for _ in order]
    for line in lines:
        lhs,rhs = line.strip().split("=")
        if lhs.startswith("float u"):
            at = max(0,rank[lhs[6:]]-ahead)
        else:
            at = max(rank[key] for key in re.findall(r"\b[uw]\d+\b",rhs))
            if lhs.startswith("float w"):
                rank[lhs[6:]] = at
            else:
                assert lhs.startswith("y[")
        groups[at].append(line)
    return [s for row in groups for s in row]


def build(d,k,reg):
    n = 2*d*k
    assert d in (9,10) and k in (64,512)
    groups,layers,live,widths,forward = cut(d)
    rank = sum(map(len,groups))
    cap = max(map(len,groups))
    assert cap <= 4*d*d
    area = k*k
    space = dict.fromkeys(("ca","cb","cc"),4*live*area)
    space.update(x=4*cap*area,y=4*cap*area)
    lines,plan = [],[]
    price = words = 0
    natural = f"uint j=(i/{k})*{n}+i%{k};"
    packed = natural
    output = ""
    if reg:
        header,mid = kernel(k,1,"s",2,2,1,4,2)
        # Transform directly from raw A,B to the packed cut. Only
        # these two kernels have to permute the operand addresses.
        t = k//8
        packed = f"""uint p=i/128, side=(i/2)%2, lane=(i/4)%32;
    uint tile=p*2+side, loc=pair_pos(lane);
    uint j=(tile/{t}*8+loc/4)*{n}+tile%{t}*8+2*(loc%4)+i%2;"""
        output = f"""uint tile=i/64,loc=pair_pos(i/2%32);
    uint j=(tile/{t}*8+loc/4)*{k}+tile%{t}*8+2*(loc%4)+i%2;"""
    else:
        header = "#include <metal_stdlib>\nusing namespace metal;\n"

    def emit(name,src,dst,indices,targets,fn,index="",front=False,finish=False,seen=None):
        nonlocal price,words
        plan.append(dict(name=name,source="wide.metal",buffers=[src,dst],threads=area))
        lines.append(f"""kernel void {name}(device const float *x,device float *y,
    uint i [[thread_position_in_grid]]) {{
    {index}""")
        begin = len(lines)
        base,step = ("j",k) if front else ("i",area)
        data = []
        for i,idx in enumerate(indices):
            lines.append(f"    float u{i}=x[{base}+{step*idx}u];")
            data.append(Float(f"u{i}",lines))
            words += 1
        start = len(lines)
        values = fn(data)
        price += len(lines)-start
        step = k if finish else area
        base = "j" if finish or seen is not None and reg else "i"
        for idx,val in zip(targets,values,strict=True):
            plus = seen is not None and idx in seen
            lines.append(f"    y[{base}+{idx*step}u]{'+=' if plus else '='}{val.text};")
            words += 1+int(plus)
            price += int(plus)
            if seen is not None:
                seen.add(idx)
        if front:
            lines[begin:] = stream(lines[begin:],d)
        lines.append("}")

    blocks = range(2*d)
    for s,label in enumerate("ab"):
        emit(f"front{s}",label,"c"+label,[r*n+c for r in blocks for c in blocks],
             range(live),layers[s].front.apply,packed,front=True)
    seen = set()
    for j,ids in enumerate(groups):
        count = len(ids)
        for s,label in enumerate("ab"):
            keys,sub = layers[s].groups[j]
            emit(f"map{s}_{j}","c"+label,"xy"[s],keys,range(count),sub.apply)
        if reg:
            plan.append(dict(mid,threads=mid["threads"]*count,buffers=["x","y","out"]))
        else:
            plan.append(dict(gemm=[k,k,k,count],buffers=["x","y","out"]))
        keys,sub = layers[2].groups[j]
        emit(f"adj{j}","out","cc",range(count),keys,sub.transpose,output,seen=seen)
    assert seen==set(range(live))
    emit("finish","cc","out",range(live),[c*n+r for r in blocks for c in blocks],
         layers[2].front.transpose,natural,finish=True)
    assert price==sum(forward)+rank-4*d*d
    assert words==3*(4*d*d+live+rank)+4*sum(widths)-live
    m = k//2 if reg else k
    tiles = rank*(7 if reg else 1)
    products = tiles*m**3
    inner = rank*m*m*(10*(k//32)+8) if reg else 0
    total = price*area+inner+2*products-(0 if reg else tiles*area)
    stats = dict(order=2*d,rank=rank,leaf=m,tiles=tiles,products=products,
                 forward=forward,linear=price*area,inner_maps=inner,total=total,
                 batches=list(map(len,groups)),widths=widths,live=live,map_words=words*area)
    return header+"\n"+"\n".join(lines)+"\n",plan,space,stats
