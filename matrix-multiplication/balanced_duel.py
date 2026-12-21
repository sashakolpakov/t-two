"""Specialize rank-48 inner maps using the same outer streaming as fixed Strassen."""
import blocked_bench as bb
import orbit_maps as om
import rank_duel as rd


def forms(kind):
    if kind=="g":
        return bb.forms()
    assert kind=="qg"
    om.check_binary("q")
    basis = [[int(i==j) for j in range(4)] for i in range(4)]
    x,y = [list(zip(*(om.binary(v,s,"q") for v in basis),strict=True)) for s in (0,1)]
    z = [om.binary([int(i==j) for j in range(7)],2,"q") for i in range(7)]
    return x,y,z


def specialized(n,kind,tapes):
    m = n//8
    lines = ["#include <metal_stdlib>","using namespace metal;"]
    local = f"    uint j=(i/{m}u)*{n}u+i%{m}u;"
    outer = [(n//2)*(r*n+c) for r in range(2) for c in range(2)]
    inner = [m*(r*n+c) for r in range(4) for c in range(4)]
    x,y,z = forms(kind)
    seen = set()
    ops = 0

    def term(name,w):
        nonlocal ops
        if abs(w)==1:
            return name
        ops += 1
        return f"({float(abs(w)):.17e}f*{name})"

    for g in range(7):
        lines += [f"""kernel void pack_{g}(device const float *a,device const float *b,
                device float *x,device float *y,uint i [[thread_position_in_grid]]) {{""",local]
        for row,arg,dst,tape in [(x[g],"a","x",tapes[0]),(y[g],"b","y",tapes[1])]:
            for k,offset in enumerate(inner):
                terms = [("+" if w>0 else "-")+term(f"{arg}[j+{base+offset}u]",w)
                         for w,base in zip(row,outer,strict=True) if w]
                ops += len(terms)-1
                lines.append(f"    float {arg}{k}="+''.join(terms).lstrip('+')+";")
            start = len(lines)
            v = tape.apply([om.Expr(f"{arg}{k}",lines) for k in range(16)])
            ops += len(lines)-start
            for k,wire in enumerate(v):
                lines.append(f"    {dst}[i+{k*m*m}u]={wire.text};")
        lines += ["}",f"""kernel void scatter_{g}(device const float *z,device float *out,
                    uint i [[thread_position_in_grid]]) {{""",local]
        for k in range(48):
            lines.append(f"    float z{k}=z[i+{k*m*m}u];")
        start = len(lines)
        raw = tapes[2].transpose([om.Expr(f"z{k}",lines) for k in range(48)])
        v = [raw[4*j+i] for i in range(4) for j in range(4)]
        ops += len(lines)-start
        for w,base in zip(z[g],outer,strict=True):
            if not w:
                continue
            if base in seen:
                mode = "+=" if w>0 else "-="
                ops += 16
            else:
                mode = "=" if w>0 else "=-"
                seen.add(base)
            for offset,wire in zip(inner,v,strict=True):
                lines.append(f"    out[j+{base+offset}u]{mode}{term(wire.text,w)};")
        lines.append("}")
    assert len(seen)==4
    if kind=="g":
        assert ops==7*410+18*16
    return "\n".join(lines)+"\n",ops


def specification(n,labels,seed,cycles,source):
    assert set(labels)=={"fixed2","fixed3","g3","qg3"}
    plan,text,stats = rd.specification(n,["fixed2","fixed3"],seed,1,None)
    plan["order"] = rd.orders(labels,seed,cycles)
    tapes = rd.archive(source)["g"]
    m = n//8
    for label in ("g3","qg3"):
        path = label+".metal"
        text[path],ops = specialized(n,label[:-1],tapes)
        plan["methods"][label] = [
            dict(gemm=[m,m,m,48],buffers=s["buffers"]) if "gemm" in s else dict(s,source=path)
            for s in plan["methods"]["fixed3"]]
        stats[label] = dict(leaf=m,batch=48,groups=7,products=336*m**3,linear=ops*m*m,
                            total=(336*(2*m-1)+ops)*m*m)
    return plan,text,stats


if __name__=="__main__":
    rd.main(specification,("balanced_duel.py",))
