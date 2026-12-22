"""Half-width packed operands and quarter-sized accumulators for C2."""
from copy import deepcopy
import re
from unittest.mock import patch
import compact_wide
import quad_metal
import wide_metal


def leaf(src, k, r, zbase):
    """Keep the original reduction order. Only Y and Z have a shorter row."""
    t, u = k//8, r//8
    g = r//32
    cluster = min(4,g)
    begin = src.index("    uint off=g/")
    end = src.index("float2 p0_0",begin)
    stop = src.index("kernel void front0",end)
    header = f"""    uint batch=g/{g*g}u;
    g%={g*g}u;
    uint row=(g/{cluster})%{g}*4, col=(g%{cluster}+g/{cluster*g}*{cluster})*4;
    x+=batch*{r*k//4}u+lane+row*{t}u*16u;
    y+=batch*{r*k//4}u+lane+col*16u;
    z+={zbase//2}u+batch*{r*r//2}u+lane+(row*{u}u+col)*32u;
"""
    def load(m):
        i,j = divmod(int(m[1]),t)
        assert i<2 and j in (0,2)
        return f"y[(k*{u}+{i*u+j})*16]"
    def store(m):
        i,j = divmod(int(m[1]),32*t)
        assert i<4 and j in range(0,128,32)
        return f"z[{i*32*u+j}]"
    body,loads = re.subn(rf"y\[\(k\*{t}\+(\d+)\)\*16\]",load,src[end:stop])
    body,stores = re.subn(r"z\[(\d+)\]",store,body)
    assert loads==body.count("y[")==4 and stores==body.count("z[")==16
    return src[:begin]+header+body+src[stop:]


def method(n):
    with patch.object(compact_wide,"build",wide_metal.build):
        src,plan,_,info = quad_metal.method(n,"c2")
    k,r = n//20,n//40
    half,quarter = r*k,r*r
    live,cap = info["live"],max(info["batches"])
    zbase = live*half
    # The leaf writes after the last A wire in the same allocation.
    space = dict(ca=zbase+cap*quarter,cb=zbase,cc=live*quarter,x=cap*half,y=cap*half)
    src = leaf(src,k,r,zbase)
    def shader(m):
        name,args,body = m.groups()
        front = name.startswith("front")
        finish = name=="finish"
        adj = name.startswith("adj")
        if name=="front1" or adj:
            old = f"(tile/{k//8}*8+loc/4)*{k if adj else n}+tile%{k//8}*8"
            assert body.count(old)==1
            body = body.replace(old,f"(tile/{r//8}*8+loc/4)*{r if adj else n}+tile%{r//8}*8")
        if finish:
            old = f"(i/{k})*{n}+i%{k}"
            assert body.count(old)==1
            body = body.replace(old,f"(i/{r})*{n}+i%{r}")
        if front or finish:
            args = args.replace("uint i [[","constant uint *origin,uint i [[")
            body = "\n    "+("x" if front else "y")+"+=origin[0];"+body
        def address(p):
            ptr,index,raw = p.groups()
            if (front and ptr=="x") or (finish and ptr=="y"):
                assert index=="j"
                return p[0]
            block,rem = divmod(int(raw),k*k)
            cut = (adj or front)==(ptr=="y") if not finish else True
            assert not rem and block < (live if cut else cap)
            offset = block*(quarter if adj or finish else half)
            if adj and ptr=="x":
                offset += zbase
            return f"{ptr}[{index}+{offset}u]"
        body,count = re.subn(r"\b([xy])\[([ij])\+(\d+)u\]",address,body)
        assert count==body.count("x[")+body.count("y[") and count
        return "kernel void "+name+args+"{"+body+"}"
    src,count = re.subn(r"kernel void (front[01]|map[01]_\d+|adj\d+|finish)(\([^{}]*\))\s*\{([^{}]*)\}",shader,src)
    assert count==90
    for step in plan:
        name = step["name"]
        scale = 2 if name.startswith(("front","map")) else 4
        assert step["threads"]%(scale*32)==0
        step["threads"]//=scale
        if name=="leaf" or name.startswith("adj"):
            step["buffers"] = ["ca" if b=="out" else b for b in step["buffers"]]
    # Walk clockwise so each turn replaces a single operand.
    stages = []
    last = (None,None)
    for row,col in ((0,0),(0,r),(r,r),(r,0)):
        for s,pos in enumerate((row,col)):
            if last[s]!=pos:
                stages.append(dict(plan[s],params=[pos*n if s==0 else pos]))
        stages.extend(deepcopy(plan[2:]))
        stages[-1]["params"] = [row*n+col]
        last = row,col
    layers = wide_metal.cut(10)[1]
    extra = sum(sum(len(t.gates) for _,t in layer.groups) for layer in layers[:2])
    extra = extra*k*k+len(layers[1].front.gates)*half
    info["linear"] += extra
    info["total"] += extra
    info["map_words"] += 2*k*k*(sum(info["widths"])+info["rank"])+half*(400+live)
    info.update(extra_ops=extra,quadrants=4)
    return src,stages,{key:4*v for key,v in space.items()},info
