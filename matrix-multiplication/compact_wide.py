"""Give the fixed wide products a minimum-size cut for their batch order.

The three leaf work regions are dedicated. The final output can hold input
wires beyond the leaf region until the last batch. No cut value migrates.
"""
from functools import cache
import re

import wide_metal as wide


@cache
def lifetime(d):
    groups,layers,live,_,_ = wide.cut(d)
    cap = max(map(len,groups))
    tail,rem = divmod(4*d*d-cap,2)
    assert not rem
    # Track reads independently since the labels of wires need not agree.
    last = [{w:j for j,(keys,_) in enumerate(t.groups) for w in keys}
            for t in layers[:2]]
    first = {}
    for j,(keys,_) in enumerate(layers[2].groups):
        for w in keys:
            first.setdefault(w,j)
    assert all(sorted(a)==list(range(live)) for a in (*last,first))
    # Peak number of additional live slots relative to the two full inputs.
    pressure = [sum(t<=j for t in first.values()) -
                sum(t<=j for use in last for t in use.values())
                for j in range(len(groups))]
    extra = max(0,max(pressure))
    width = live-tail
    sizes = dict(ca=width,cb=width,cc=extra,x=cap,y=cap)
    inputs = []
    retired = []
    for s,name in enumerate(("ca","cb")):
        layout = {}
        for i,w in enumerate(sorted(last[s],key=lambda w:(last[s][w],w))):
            if i<width:
                layout[w] = name,i
                retired.append((last[s][w],i,name))
            else:
                layout[w] = "out",cap+s*tail+i-width
        inputs.append(layout)
    # Give the spill wires the first available slots, in birth order.
    retired.sort()
    outputs = {}
    for i,(w,j) in enumerate(first.items()):
        if i<extra:
            outputs[w] = "cc",i
        else:
            end,index,name = retired[i-extra]
            assert end<=j
            outputs[w] = name,index
    assert len(set(outputs.values()))==live
    assert (width,extra,cap)=={9:(309,288,136),10:(359,396,144)}[d]
    assert 12*d*d+sum(sizes.values())=={9:2150,10:2602}[d]
    return sizes,inputs,outputs,pressure


def build(d,k,reg):
    """Keep every arithmetic instruction, replacing only bindings and offsets."""
    code,plan,_,stats = wide.build(d,k,reg)
    sizes,inputs,outputs,_ = lifetime(d)
    space = {name:4*k*k*m for name,m in sizes.items()}
    passes = {s["name"]:s for s in plan if s.get("name","leaf")!="leaf"}
    visited = set()

    def move_kernel(m):
        name,body = m.groups()
        src,dst = passes[name]["buffers"]
        assert name not in visited
        visited.add(name)
        reads,writes = [],[]
        live = dict(ca=inputs[0],cb=inputs[1],cc=outputs)

        def ref(u):
            side,coord,off = u.groups()
            read = side=="x"
            buf = src if read else dst
            idx = int(off)
            if buf in live:
                slot,rem = divmod(idx,k*k)
                assert rem==0
                buf,slot = live[buf][slot]
                idx = slot*k*k
            bucket = reads if read else writes
            if buf not in bucket:
                bucket.append(buf)
            return f"{buf}[{coord}+{idx}u]"

        body = re.sub(r"\b([xy])\[([ij])\+(\d+)u\]",ref,body)
        assert reads and writes and set(reads).isdisjoint(writes)
        passes[name]["buffers"] = reads+writes
        args = [f"device const float *{s}" for s in reads]
        args += [f"device float *{s}" for s in writes]
        return f"kernel void {name}("+",".join(args)+",\n"+body+"}"

    code = re.sub(r"kernel void (\w+)\(device const float \*x,device float \*y,\n([^}]+)\}",
                  move_kernel,code)
    assert visited==passes.keys()
    return code,plan,space,stats


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    for d in (9,10):
        sizes,_,_,pressure = lifetime(d)
        print("order",2*d,"scratch",sizes,"extra by batch",pressure)
        for k in (64,512):
            for register in (True,False):
                build(d,k,register)
