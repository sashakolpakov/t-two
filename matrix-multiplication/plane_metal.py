"""Stream an order-16 trilinear formula on a common Metal/MPS queue."""
import re
from affine_planes import layer,prices,batches
import orbit_maps as om
from register_leaf import kernel
import lift_moments as lm


class Float(om.Expr):
    def op(self,op,text):
        result = super().op(op,text)
        return Float(result.text,self.lines)

    def __neg__(self):
        return Float("(-"+self.text+")",self.lines)

    def __rmul__(self,c):
        return self*c


def stream_front(statements):
    """Visit the diagonal first, then each ordinary edge with all four entries.

    Move each arithmetic gate and store to the last input it needs. Within
    each such bucket the original topological order breaks ties. Every
    scalar expression and every rounded dependency is preserved.
    """
    order = [f"u{(8*a+i)*16+8*b+j}" for diag in (True,False)
             for i in range(8) for j in range(8) if (i==j)==diag
             for a in range(2) for b in range(2)]
    rank = {wire:i for i,wire in enumerate(order)}
    out = [[] for _ in order]
    for line in statements:
        lhs,rhs = line.strip().split("=")
        if lhs.startswith("float u"):
            at = rank[lhs[6:]]
            assert rhs.startswith("x[")
        else:
            at = max(rank[w] for w in re.findall(r"\b[uw]\d+\b",rhs))
            if lhs.startswith("float w"):
                rank[lhs[6:]] = at
            else:
                assert lhs.startswith("y[")
        out[at].append(line)
    return [s for batch in out for s in batch]


def build(n,layout="incident",register=False,frame=False,stream=True):
    assert n%512==0 and layout in ("planes","incident","contiguous")
    k = n//16
    layers = [layer(s,layout) for s in range(3)]
    schedule = batches(layout)
    prefix = "#include <metal_stdlib>\nusing namespace metal;\n"
    lines = []
    plan = []
    stat = prices(layout)
    price,words = 0,0
    if register:
        # Identical microtile to the R_S and R_G controls. Specialize
        # only the dispatch grid on batch length.
        code,mid = kernel(k,1,"s",2,2,1,4,2)
        prefix = code+"\n"
    # out is temporarily the result batch in the middle stages.
    sizes = dict.fromkeys(("ca","cb","cc"),327*k*k*4)
    sizes.update(x=144*k*k*4,y=144*k*k*4)

    def start(name,src,dst,total,extra=""):
        plan.append(dict(source="lift.metal",name=name,threads=total,buffers=[src,dst]))
        lines.append(f"""kernel void {name}(device const float *x,device float *y,
    uint i [[thread_position_in_grid]]) {{
    {extra}""")

    def read(indices,base="i",step=k*k):
        nonlocal words
        result = []
        for j in indices:
            w = f"u{len(result)}"
            lines.append(f"    float {w}=x[{base}+{j*step}u];")
            result.append(Float(w,lines))
            words += 1
        return result

    def write(indices,values,base="i",step=k*k,seen=None):
        nonlocal words,price
        for j,v in zip(indices,values,strict=True):
            plus = seen is not None and j in seen
            lines.append(f"    y[{base}+{j*step}u]{'+=' if plus else '='}{v.text};")
            words += 1+int(plus)
            price += int(plus)
            if seen is not None:
                seen.add(j)
        lines.append("}")

    def apply(f,*args,**kwargs):
        nonlocal price
        at = len(lines)
        ans = f(*args,**kwargs)
        price += len(lines)-at
        return ans

    def basis(slot,src,tmp,dst):
        nonlocal words,price
        for col in (True,False):
            a,b = (src,tmp) if col else (tmp,dst)
            start(f"basis{slot}_{int(col)}",a,b,16*k*k,
                  f"uint j="+(f"(i/{n})*{n}+i%{n};" if col else f"(i/{k})*{n}+i%{k};"))
            stride = n*k if col else k
            values = read(range(16),"j",stride)
            before = len(lines)
            v = lm.frame(values,inverse=(col==(slot!=2)),transpose=col)
            assert len(lines)-before==57
            write(range(16),v,"j",stride)
            # This kernel has sixteen times the number of threads.
            price += 16*57
            words += 15*32

    local = f"uint j=(i/{k})*{n}+i%{k};"
    for slot in range(2):
        arg = "ab"[slot]
        if frame:
            basis(slot,arg,"out","cc")
            arg = "cc"
        start(f"front{slot}",arg,("ca","cb")[slot],k*k,local)
        p = len(lines)
        x = read([r*n+c for r in range(16) for c in range(16)],"j",k)
        write(range(327),apply(layers[slot].front.apply,x))
        if stream:
            lines[p:-1] = stream_front(lines[p:-1])
    input_index = output_index = ""
    if register:
        # Same memory permutation as register_trials.packed, with one
        # scalar per thread. Pair_pos converts the hardware lane into
        # its pair of adjacent logical column coordinates.
        t = k//8
        input_index = f"""uint p=i/128, side=(i/2)%2, lane=(i/4)%32;
    uint tile=p*2+side, loc=pair_pos(lane);
    uint j=(tile/{t}*8+loc/4)*{k}+tile%{t}*8+2*(loc%4)+i%2;"""
        output_index = f"""uint tile=i/64,loc=pair_pos(i/2%32);
    uint j=(tile/{t}*8+loc/4)*{k}+tile%{t}*8+2*(loc%4)+i%2;"""

    seen = set()
    for g,group in enumerate(schedule):
        count = len(group)
        for s in (0,1):
            keys,sub = layers[s].groups[g]
            start(f"map{s}_{g}",("ca","cb")[s],"xy"[s],k*k,input_index)
            x = read(keys,"j" if register else "i")
            write(range(count),apply(sub.apply,x))
        if register:
            plan.append(dict(mid,threads=mid["threads"]*count,buffers=["x","y","out"]))
        else:
            plan.append(dict(gemm=[k,k,k,count],buffers=["x","y","out"]))
        start(f"adj{g}","out","cc",k*k,output_index)
        keys,sub = layers[2].groups[g]
        x = read(range(count))
        write(keys,apply(sub.transpose,x),"j" if register else "i",seen=seen)
    assert seen==set(range(327))
    start("finish","cc","ca" if frame else "out",k*k,local)
    z = apply(layers[2].front.transpose,read(range(327)))
    write([c*n+r for r in range(16) for c in range(16)],z,"j",k)
    if frame:
        basis(2,"ca","cc","out")
    assert words==stat["map_words"]+(3072 if frame else 0)
    assert price==stat["linear"]+(5472 if frame else 0)
    maps = price*k*k
    if register:
        h = k//2
        tiles = 2234*7
        products = tiles*h**3
        inner = 2234*h*h*(10*(k//32)+8)
        total = 2*products+inner+maps
    else:
        tiles,h,inner = 2234,k,0
        products = tiles*k**3
        total = maps+tiles*k*k*(2*k-1)
    stat.update(linear=maps,map_words=words*k*k,inner_maps=inner,
                tiles=tiles,leaf=h,products=products,total=total)
    return prefix+"\n".join(lines)+"\n",plan,sizes,stat
