"""Compare every direct input expression with its original full-width DAG."""
import re
import direct_cyclic
import live_maps
import wide_metal


def check(n):
    full = wide_metal.build(10,n//20,True)[0]
    full = live_maps.reorder(full.replace("#pragma unroll 1\n","#pragma unroll 2\n"))
    direct = direct_cyclic.method(n)[0]
    kernel = re.compile(r"kernel void (front[01]|map[01]_\d+)\([^{}]*\)\s*\{([^{}]*)\}")
    assert kernel.sub("",full)==kernel.sub("",direct)
    old,new = (dict(kernel.findall(src)) for src in (full,direct))
    assert old.keys()==new.keys() and len(old)==60
    ids = {}
    def intern(expr):
        return ids.setdefault(expr,len(ids))
    def evaluate(body,cut,packed):
        values,stores = {},{}
        prefix = []
        for line in body.strip().splitlines():
            line = line.strip()
            if line.startswith("uint "):
                prefix.append(line)
                continue
            assert line.endswith(";")
            lhs,rhs = line[:-1].split("=")
            address = re.fullmatch(r"(x|cut)\[([ij])\+(\d+)u\]",rhs)
            if address:
                ptr,coord,offset = address.groups()
                if coord=="j":
                    assert ptr=="x" and prefix==packed
                    value = intern(("input",offset))
                else:
                    assert ptr==("cut" if prefix or cut is not None and len(cut)==127 else "x")
                    value = cut[offset]
            elif rhs in values:
                value = values[rhs]
            else:
                # Preserve all signs, grouping, constants and operand order.
                expr,count = re.subn(r"\b[uw]\d+\b",lambda m:f"@{values[m[0]]}@",rhs)
                assert count in (1,2)
                value = intern(("gate",expr))
            if lhs.startswith("float "):
                assert lhs[6:] not in values
                values[lhs[6:]] = value
            else:
                key = re.fullmatch(r"y\[i\+(\d+)u\]",lhs)[1]
                assert key not in stores
                stores[key] = value
        return stores
    total = 0
    for side in (0,1):
        name = f"front{side}"
        packed = [line.strip() for line in old[name].splitlines() if line.strip().startswith("uint ")]
        assert len(packed)==3
        cuts = [evaluate(src[name],None,packed) for src in (old,new)]
        assert list(map(len,cuts))==[487,127]
        for j in range(29):
            name = f"map{side}_{j}"
            a,b = [evaluate(src[name],cut,packed) for src,cut in zip((old,new),cuts,strict=True)]
            assert a==b,name
            total += len(a)
    assert total==7980
    return total


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    for n in (1280,10240):
        print(n,check(n),"identical input expressions")
