"""Verify register coefficients, packed addresses and the front rewrite."""
import re
from itertools import product
import basis_trials as bt
import register_basis as rb
import live_maps


def emitted_maps(src,k):
    """Expand the twelve scalar gates feeding the 28 emitted register products."""
    prefix,loop = src.split("for (uint k=",1)
    assert "#pragma unroll 2\n" in prefix and prefix.count("=0.0f;")==28
    terms,tail = loop.split("}",1)
    assert terms.count("float2 w")==12 and terms.count("mac(p")==28
    assert tail.count("float2 w")==32
    A,B,C,D = [tuple(int(i==j) for j in range(4)) for i in range(4)]
    def op(a,b,sign):
        return tuple(x+sign*y for x,y in zip(a,b,strict=True))
    wires = {f"{side}{i}_{j:02b}":(side,i,v)
             for side,i in product("xy",range(2))
             for j,v in enumerate((A,op(A,B,1),op(C,D,1),D))}
    for z,x,sign,y in re.findall(r"float2 (w\d+)=(\w+)([-+])(\w+);",terms):
        a,i,u = wires[x]
        b,j,v = wires[y]
        assert (a,i)==(b,j) and z not in wires
        wires[z] = (a,i,op(u,v,1 if sign=="+" else -1))
    found = {}
    for i,j,p,x,y in re.findall(r"mac\(p(\d)_(\d)_(\d),(\w+),(\w+)\);",terms):
        i,j,p = map(int,(i,j,p))
        assert wires[x][:2]==("x",i) and wires[y][:2]==("y",j)
        found[i,j,p]=wires[x][2],wires[y][2]
    left,right,_ = rb.rl.bb.forms()
    assert len(found)==28
    for i,j,p in product(range(2),range(2),range(7)):
        assert found[i,j,p]==(tuple(left[p]),tuple(right[p]))
    # The epilogue, address computation and four input lane-pair reads
    # per side are the same as in the untransformed kernel.
    original = rb.rl.kernel(k,1,"s",2,2,2,4,2)[0]
    assert src.split("for (uint k=")[0]==original.split("for (uint k=")[0]
    # Temporary identifiers use the number of emitted instructions. The
    # shorter body shifts each of the 32 output names by eight.
    def epilogue(kernel):
        after = kernel.split("for (uint k=")[1].split("}",1)[1]
        names = re.findall(r"float2 (w\d+)=",after)
        assert len(set(names))==len(names)==32
        return re.sub(r"\bw\d+\b",lambda m:"w"+str(names.index(m[0])),after)
    assert epilogue(src)==epilogue(original)
    loads = r"^float[24] [xy]\d_.*$"
    assert re.findall(loads,src,re.M)==re.findall(loads,original,re.M)


def check_front(code,reference,k,n):
    parity = r"\n    bool offDiag=\(\(\(i/(\d+)u\)\^\(i/2u\)\)&1u\)!=0u;"
    assert re.findall(parity,code)==[str(8*k)]*2
    undo = (r"float basis(\d+)=([xab]\[j\+\d+u\]);\n"
            r"    float sum\1=basis\1\+simd_shuffle_xor\(basis\1,ushort\(2\)\);\n"
            r"    float u\1=offDiag \? sum\1 : basis\1;")
    original,loads = re.subn(undo,r"float u\1=\2;",re.sub(parity,"",code))
    assert original==reference and loads*k*k==2*n*n
    rb._check_span(k,1,8*k,2)
    for s in range(2):
        body = reference.split(f"kernel void front{s}(")[1].split("}")[0]
        assert "uint p=i/128, side=(i/2)%2, lane=(i/4)%32;" in body
        assert "uint tile=p*2+side, loc=pair_pos(lane);" in body
        assert f"uint j=(tile/{k//8}*8+loc/4)*{n}+tile%{k//8}*8+2*(loc%4)+i%2;" in body
        offsets = [int(u) for u in re.findall(r"\[j\+(\d+)u\]",body)]
        assert sorted(offsets)==[i*n+j for i in range(0,n,k) for j in range(0,n,k)]


def verify(n):
    cyclic,plan,space,raw = bt.method(n,"cyclic")
    tuned,steps,region,counts = bt.method(n,"c2")
    assert (steps,region,counts)==(plan,space,raw)
    modes = live_maps.verify(cyclic.replace("#pragma unroll 1\n","#pragma unroll 2\n"),
                             tuned,plan,space,n)
    for label,changed in (("c2","cb"),("rs2","rsb")):
        code,plan,space,stats = prog = bt.method(n,label)
        control = label=="rs2"
        if control:
            rs,steps,region,original = bt.method(n,"rs")
            assert rs.replace("#pragma unroll 1\n","#pragma unroll 2\n")==code
            assert original==stats and space==region
        rb._check_program(prog,control)
        k = 2*stats["leaf"]
        head = rb.rl.kernel(k,1,"s",2,2,2,4,2)[0]
        new = rb.kernel(k,1,unroll=2)[0]
        emitted_maps(new,k)
        assert code.startswith(head)
        replaced = new+code[len(head):]
        result,stages,allocated,bill = bt.method(n,changed)
        assert (stages,allocated)==(plan,space)
        assert result==rb.pack(replaced,k,control)
        assert bill["basis_adds"]==2*(stats["tiles"]//7)*k*k
        if not control:
            front,stages,allocated,shared = bt.method(n,"cf")
            assert (stages,allocated)==(plan,space)
            check_front(front,replaced,k,n)
            assert bill["total"]-shared["total"]==bill["basis_adds"]-2*n*n
    print(n,"verified",len(modes),"map reorderings and both horizontal bases")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    rb._check_forms()
    for n in (1024,8192,10240):
        verify(n)
