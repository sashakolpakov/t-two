"""An output strip as temporary space for the Y cut in a cyclic GEMM.

Use the unaliased order-20 maps, one Y front and one X front per strip.
All origins and K loops are unchanged. The unfilled last strip of the final
output stores exactly 100 full cut blocks, disjoint from all earlier writes.
"""
from copy import deepcopy
import re
from unittest.mock import patch

import compact_wide
import quad_metal as qm
import wide_metal as wm


def leaf(src,k,r):
    # Keep the original K loop and storage order inside each X and Z.
    # Only the batch strides and grid of output regions change.
    g,h = k//32,r//32
    cluster = min(g,4)
    def change(m):
        name,body = m.groups()
        stop = body.index("float2 p0_0")
        header,tail = body[:stop],body[stop:]
        def replace(a,b):
            nonlocal header
            if a not in header:
                raise ValueError((name,a,header))
            header = header.replace(a,b)
        replace(f"=g/{g*g}",f"=g/{h*g}")
        replace(f"g%={g*g}",f"g%={h*g}")
        replace(f"g/{cluster})%{g}*",f"g/{cluster})%{h}*")
        replace(f"+g/{cluster*g}*",f"+g/{cluster*h}*")
        if name=="path_leaf":
            replace(f"dst*{k*k//2}u",f"dst*{r*k//2}u")
            replace(f"255u)*{k*k//4}u;\n    device const float4 *y",
                    f"255u)*{r*k//4}u;\n    device const float4 *y")
            tail = tail.replace(f"x=X+((entry>>16)&255u)*{k*k//4}u;",
                                f"x=X+((entry>>16)&255u)*{r*k//4}u;")
            assert f"x=X+((entry>>16)&255u)*{r*k//4}u;" in tail
        else:
            # Y still has k*k elements per product. Use a distinct batch
            # stride for X and Z. Both source variants put lane in off.
            divisor = 4 if "y+=off+" in header else 2
            replace(f"=g/{h*g}*{k*k//divisor}+lane",f"=g/{h*g}*{r*k//divisor}+lane")
            replace("g%=",f"uint yoff=g/{h*g}*{k*k//4}+lane;\n    g%=")
            if "y+=off+" in header:
                replace("y+=off+","y+=yoff+")
            else:
                replace("y+=(off+lane)/2+","y+=yoff+")
        return "kernel void "+name+header+tail
    # Leaf bodies contain nested loops. End each region at the next kernel.
    return re.sub(r"kernel void (leaf|path_leaf)(\(.*?)(?=kernel void |\Z)",change,src,flags=re.S)

def method(n,label):
    """Retain full Y and stream the output in 32-row-aligned strips."""
    assert n in (1280,10240) and label in ("c2","csq","ctp","cp")
    k = n//20
    ns = 4 if k==512 else 2
    r = k//ns
    # Building with the full, unaliased cut first lets the lifetime and
    # address changes stay independent of both path and basis generation.
    with patch.object(compact_wide,"build",wm.build):
        src,plan,regions,info = qm.method(n,label)
    assert regions["ca"]==regions["cb"]==regions["cc"]==487*4*k*k
    # Out's last quarter spans 20 row bands, each 5 contiguous blocks.
    def slot(v):
        assert 0<=v<100
        return (v//5*k+3*k//4)*n + v%5*k*k
    newplan = {m["name"]:m for m in plan if m["name"] not in ("leaf","path_leaf")}
    def shader(m):
        name,args,body = m.groups()
        step = newplan[name]
        band = not name.startswith(("front1","map1_"))
        if band:
            step["threads"]//=ns
            def scale(p):
                i,j,off = p.groups()
                w,rem = divmod(int(off),k*k)
                assert not rem
                return f"{i}[{j}+{w*r*k}u]"
            pattern = r"([xy])\[(i|j|dst)\+(\d+)u\]"
            def select(p):
                if name=="front0" and p[1]=="x" or name=="finish" and p[1]=="y":
                    return p[0]
                return scale(p)
            body = re.sub(pattern, select, body)
            if name in ("front0","finish"):
                args = args.replace("uint i [[","constant uint *origin,uint i [[")
                ptr = "x" if name=="front0" else "y"
                body = "\n    "+ptr+"+=origin[0];"+body
        else:
            ptr = "y" if name=="front1" else "x"
            base = "dst" if name=="front1" and label in ("csq","ctp") else "i"
            area = k*k
            visited = []
            def redirect(p):
                w,rem = divmod(int(p[1]),area)
                if rem or w>=487:
                    raise ValueError((name,p[0]))
                visited.append(w)
                if w<387:
                    return p[0]
                off = slot(w-387)
                row,col = divmod(off,n)
                if row%k < k-r or col+area > r*n or off+area > n*n:
                    raise ValueError((name,w,off))
                return f"spare[{base}+{off}u]"
            pattern = rf"\b{ptr}\[{base}\+(\d+)u\]"
            if name=="front1":
                pattern += r"(?==)"
            accesses = len(re.findall(rf"\b{ptr}\s*\[",body))
            body = re.sub(pattern,redirect,body)
            if not visited or len(visited)!=accesses:
                raise ValueError(f"{name}: unexpected cut access")
            if name=="front1" and sorted(visited)!=list(range(487)):
                raise ValueError("front1 must write each cut block exactly once")
            if "spare[" in body:
                typ = "float" if name=="front1" else "const float"
                args = args.replace("uint i [[",f"device {typ} *spare,uint i [[")
                step["buffers"].append("out")
        return "kernel void "+name+args+"{"+body+"}"
    src,count = re.subn(r"kernel void (front[01]|map[01]_\d+|adj\d+|finish)(\([^{}]*\))\s*\{([^{}]*)\}",
                        shader,src)
    assert count==90
    src = leaf(src,k,r)
    # The leaf previously used the final output for intermediate products.
    # It now writes only the current compact strip into z.
    for step in plan:
        name = step["name"]
        if name in ("leaf","path_leaf"):
            assert step["buffers"]==["x","y","out"]
            step["buffers"][-1] = "z"
            step["threads"]//=ns
        if name.startswith("adj"):
            assert step["buffers"]==["out","cc"]
            step["buffers"][0] = "z"
    assert [p["name"] for p in plan[:2]]==["front0","front1"]
    stages = [plan[1]]
    for j in range(ns):
        band = deepcopy([plan[0],*plan[2:]])
        assert [band[0]["name"],band[-1]["name"]]==["front0","finish"]
        band[0]["params"] = [r*j*n]
        band[-1]["params"] = [r*j*n]
        stages.extend(band)
    # Re-evaluate the Y suffix without changing its input cut. Every other
    # dispatch partitions the original work exactly by output row.
    layers = wm.cut(10)[1]
    repeated = sum(len(sub.gates) for _,sub in layers[1].groups)
    ysize = info.get("unique_per_slot",3990)
    assert info["forward"][1]==len(layers[1].front.gates)+repeated
    repeat_ops = k*k*(ns-1)*repeated
    info["total"] += repeat_ops
    info["linear"] += repeat_ops
    info["map_words"] += k*k*(ns-1)*(sum(info["widths"])+ysize)
    info.update(strips=ns,strip_rows=r,extra_ops=repeat_ops)
    sizes = dict(ca=487*r*k,cb=387*k*k,cc=487*r*k,x=144*r*k,y=144*k*k,z=144*r*k)
    space = {a:4*b for a,b in sizes.items()}
    assert space["cb"]+4*k*k*100==regions["cb"]
    return src,stages,space,info
