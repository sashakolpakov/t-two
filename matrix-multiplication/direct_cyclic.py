"""One full C2 contraction with a small stored input cut.

Use the first 144 blocks of out for the leaf and 127 each for the two
input cuts. Rebuild the ordinary directed edges at their use sites.
"""
import re
import live_maps
import wide_metal as wm


def method(n):
    if n not in (1280,10240):
        raise ValueError(n)
    k = n//20
    area = k*k
    src,plan,space,info = wm.build(10,k,True)
    groups,layers,live,widths,forward = wm.cut(10)
    cap = max(map(len,groups))
    assert cap==144 and live==487 and cap+2*127<=400
    steps = {s["name"]:s for s in plan}
    gates = words = 0
    packed = re.search(r"kernel void front0\([^{}]+\{(.*?)    float u",src,re.S)[1]

    def emit(name,side,inputs,targets,front,suffix=None):
        nonlocal gates,words
        lines = []
        def load(ptr,index,offset):
            nonlocal words
            key = f"u{len(lines)}"
            lines.append(f"    float {key}={ptr}[{index}+{offset}u];")
            words += 1
            return wm.Float(key,lines)
        raw = []
        for idx in inputs:
            row,col = divmod(idx-1,20)
            assert 0<=row<20
            raw.append(load("x","j",(row*n+col)*k))
        values = front.apply(raw)
        gates += len(front.gates)
        buffers = ["ab"[side]]
        args = ["device const float *x"]
        if suffix is not None:
            keys,tape,positions = suffix
            values = dict(zip(targets,values,strict=True))
            if len(values)!=len(keys):
                buffers.append("out")
                args.append("device const float *cut")
                for key in keys:
                    if key not in values:
                        values[key] = load("cut","i",positions[key]*area)
            values = tape.apply([values[key] for key in keys])
            gates += len(tape.gates)
            targets = range(len(values))
            buffers.append("xy"[side])
        else:
            buffers.append("out")
        args.append("device float *y")
        steps[name]["buffers"] = buffers
        for dest,val in zip(targets,values,strict=True):
            lines.append(f"    y[i+{dest*area}u]={val.text};")
            words += 1
        if suffix is None:
            assert inputs==list(range(1,401))
            lines = wm.stream(lines,10)
        return ("kernel void "+name+"("+",".join(args)+",\n    uint i [[thread_position_in_grid]]) {"
                +(packed if inputs else "\n")+"\n".join(lines)+"\n}")

    replacements = {}
    for side,layer in enumerate(layers[:2]):
        f = layer.front
        ordinary = set(range(10+10*side,370+10*side))
        keep = sorted(set(range(live))-ordinary)
        positions = {key:cap+127*side+j for j,key in enumerate(keep)}
        def restrict(keys):
            return wm.extract(f,f.n,[f.outputs[key] for key in keys])
        inputs,tape = restrict(keep)
        name = f"front{side}"
        replacements[name] = emit(name,side,inputs,list(positions.values()),tape)
        for j,(keys,sub) in enumerate(layer.groups):
            direct = [key for key in keys if key in ordinary]
            inputs,tape = restrict(direct)
            name = f"map{side}_{j}"
            replacements[name] = emit(name,side,inputs,direct,tape,(keys,sub,positions))
    src,count = re.subn(r"kernel void (front[01]|map[01]_\d+)\([^{}]*\)\s*\{[^{}]*\}",
                        lambda m:replacements.pop(m[1]),src)
    assert count==60 and not replacements
    src = live_maps.reorder(src.replace("#pragma unroll 1\n","#pragma unroll 2\n"))
    delta = (gates-sum(forward[:2]))*area
    info["linear"] += delta
    info["total"] += delta
    info["map_words"] += (words-2*(400+live+sum(widths)+info["rank"]))*area
    info.update(extra_ops=delta,stored_per_input=127,input_gates=gates,input_words=words)
    return src,plan,{key:space[key] for key in ("cc","x","y")},info
