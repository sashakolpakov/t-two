"""Transport the two register basis maps through the outer matrix tensor.

Each thread owns a single float (lift) or a pair (standard controls). A
group of eight threads per scalar component holds four successive fragment
columns on the rows r and r xor 2. The stores retain the old packed format.
"""
from functools import cache
import re
import basis_trials as bt
import square_digit as sd
import two_pass_digit as tp

LABELS = ("rs2","rsq","rg2","rgq","c2","csq","ctp","cp")


def base(n,label):
    """Return the original twofold unroll request with a valid cluster."""
    assert n in (1280,10240) and label in ("rs2","rg2","c2")
    if n==10240:
        return bt.method(n,label)
    if label!="c2":
        return bt.fc.method("ss22212" if label=="rs2" else "gs22212",n)
    src,steps,space,stats = bt.compact.method(n,"wide_reg")
    src = bt.live_maps.reorder(src.replace("#pragma unroll 1\n","#pragma unroll 2\n"))
    return src,steps,space,stats


def layout(n,k,control,paired):
    t,g = k//8,k//32
    assert k%32==0
    width = 1+int(control)
    source = "idx*2" if control else "i"
    addr = f"(tile/{t}*8+loc/4)*{n//width}+tile%{t}*{8//width}+"+(
        "loc%4" if control else "2*(loc%4)+i%2")
    test = "hi!=0u" if paired else "(hi==1u || hi==2u)"
    if paired:
        mask = f"(hi==3u ? {12//width}u : {4//width}u)"
    else:
        mask = f"{4//width}u"
    return f"""uint raw={source}, block=raw/512, lane=(raw/16)%32;
    uint r=block/{2*g}*4+(block/{g})%2+((raw/8)%2)*2;
    uint c=block%{g}*4+(raw/2)%4, tile=r*{t}+c, loc=pair_pos(lane);
    uint j={addr};
    uint dst=tile/2*128+lane*4+tile%2*2+raw%2;
    bool low=((r^c)&1u)!=0u;
    uint hi=(r&2u)+((c/2)&1u);
    bool high={test};
    ushort peer=ushort(((raw/{width})^{mask})&31u);"""


def change(src,n,k,control,paired):
    """Act on four raw or packed fragments, first low then high."""
    typ = "float2" if control else "float"
    lowmask = 1 if control else 2
    def sums(name,value,target):
        return f"""{typ} {name}a={value};
    {typ} {name}b={name}a+simd_shuffle_xor({name}a,ushort({lowmask}));
    {typ} {name}c=low ? {name}b : {name}a;
    {typ} {name}d={name}c+simd_shuffle({name}c,peer);
    {target}=high ? {name}d : {name}c;"""
    tag = "pack_\\d+" if control else "front[01]"
    def rewrite(m):
        header,body = m.groups()
        pattern = (r"uint p=idx/64,.*?uint zidx=tile\*64\+lane\*2;" if control else
                   r"uint p=i/128,.*?uint j=\(tile/.*?;")
        body,ns = re.subn(pattern,layout(n,k,control,paired),body,flags=re.S)
        assert ns==1
        if control:
            def emit(v):
                side,off,value = v.groups()
                return sums(side+off,value,f"{side}[(dst+{off}u)/2]")
            body,count = re.subn(r"([xy])\[\(i\+(\d+)u\)/2\]=([^;]+);",emit,body)
            assert count in (96,98)
        else:
            def emit(v):
                i,value = v.groups()
                return sums("f"+i,value,"float u"+i)
            body,count = re.subn(r"float u(\d+)=([xab]\[j\+\d+u\]);",emit,body)
            assert count==(n//k)**2
            body,stores = re.subn(r"\[i\+(\d+)u\]=",r"[dst+\1u]=",body)
            assert stores==487
        return header+body+"}"
    source,count = re.subn(r"(kernel void "+tag+r"\([^{}]*\{)([^{}]*)\}",rewrite,src)
    assert count==(7 if control else 2)
    return source


def method(n,label):
    assert label in LABELS
    if label=="cp":
        import path_metal
        return path_metal.method(n)
    if label in ("rs2","rg2","c2"):
        return base(n,label)
    control = label.startswith("r")
    pair = label=="ctp"
    old = label[:2]+"2" if control else "c2"
    src,plan,space,stats = base(n,old)
    k,rank = 2*stats["leaf"],stats["tiles"]//7
    cluster = 1 if control and n==1280 else 4
    before,dispatch = sd.rl.kernel(k,1,"s",2,2,2,cluster,2)
    assert src.startswith(before)
    module = tp if pair else sd
    after,step = module.kernel(k,1,cluster=cluster,unroll=2 if pair else 1)
    assert step==dispatch
    changed = change(src[len(before):],n,k,control,pair)
    outer = stats["outer_maps"] if control else stats["linear"]
    counts = module.bill(k,rank,n,outer,shared=not control)
    assert changed.count("simd_shuffle(")*2*k*k==counts["basis_adds"]
    assert sum(s["threads"] for s in plan if s["name"]=="leaf")==rank*step["threads"]
    updated = dict(stats,**counts)
    # The second loop in the two-pass method starts with nonzero sums.
    updated["init_add"] = (21 if pair else 49)*rank*updated["leaf"]**2
    if not control:
        # Each float4 = two matrix fragments for one lane. Two-pass
        # rereads four extra high groups of four fragments on each step.
        updated["leaf_read_blocks"] = (2+int(pair))*rank*(k//32)
    return after+changed,plan,space,updated


@cache
def check_indices(k,width,paired):
    """One full tile band. Higher bands simply translate both row offsets."""
    assert width in (1,2) and k%32==0
    t,g = k//8,k//32
    def tile(raw):
        block = raw//512
        return (4*(block//(2*g))+block//g%2+2*(raw//8%2),
                4*(block%g)+raw//2%4,raw//16%32,raw%2)
    stores = set()
    for raw in range(0,32*k,width):
        r,c,lane,part = tile(raw)
        z = r*t+c
        dst = z//2*128+lane*4+z%2*2+part
        assert dst%width==0
        stores.update(range(dst,dst+width))
        hi = (r&2)+(c//2&1)
        if paired and hi==3:
            shift = 12
            target = r^2,c^2
        else:
            shift = 4
            target = r,c^2
        assert (raw^shift)//(32*width)==raw//(32*width)
        assert tile(raw^shift)==(*target,lane,part)
        assert tile(raw^2)==(r,c^1,lane,part)
    assert stores==set(range(32*k))
