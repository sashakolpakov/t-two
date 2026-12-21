"""Complete GPU products with a choice of FP32 MPS or in-register last digit."""
from fractions import Fraction
import re
from hashlib import sha256
from functools import cache
import balanced_duel as bd
import check_printed as cp
import cycle_trials as ct
import register_leaf as rl
from weighted_lita import Tape


def blocks():
    text = cp.SOURCE.read_text()
    groups = re.findall(r"\\begin{verbatim}\n([ABC]\n.*?)\\end{verbatim}", text, re.S)
    assert [g[0] for g in groups]==list("ABC")
    return groups


@cache
def tapes():
    slots = []
    for raw in blocks():
        t = Tape(16)
        name,*tokens = raw.split()
        for x in tokens[:tokens.index("=")]:
            if x[0] in "ht":
                t.scale(int(x[1:]),Fraction(1,2) if x[0]=="h" else 3)
            else:
                a,b = re.fullmatch(r"(-?\d+)([+-]\d+)",x).groups()
                t.add(int(a),int(b))
        t.outputs = [int(x) for x in tokens[tokens.index("=")+1:]]
        assert len(t.outputs)==48
        slots.append(t)
    return slots


def packed(code,n,m,layout):
    # Convert map wires into pairs that agree with the probed register layout.
    pattern = f"uint j=(i/{m}u)*{n}u+i%{m}u;"
    assert code.count(pattern)==14
    t = m//8
    index = f"""uint tile=idx/32, lane=idx%32, loc=pair_pos(lane);
    uint j=(tile/{t}*8+loc/4)*{n//2}+tile%{t}*4+loc%4;
    uint i=idx*2, aidx=((tile%{t})*{t}+tile/{t})*64+2*lane;"""
    if layout>=2:
        # Interleave two horizontal 8x8 tiles in the packed input.
        # Output remains a single tile per group of 32 vector lanes.
        index = f"""uint p=idx/64, side=idx%2, lane=idx/2%32;
    uint tile=p*2+side, loc=pair_pos(lane);
    uint j=(tile/{t}*8+loc/4)*{n//2}+tile%{t}*4+loc%4;
    uint i=idx*2, aidx=((p%{t//2})*{t}+p/{t//2})*128+idx%64*2;
    uint zidx=tile*64+lane*2;"""
        code = code.replace("z[i+","z[zidx+")
    code = code.replace("uint i [[","uint idx [[").replace(pattern,index)
    code = code.replace("float ","float2 ")
    if layout in (0,3):
        code = code.replace("x[i+","x[aidx+")
    code = re.sub(r"([xyz])\[((?:zidx|aidx|i)\+\d+u)\]",r"\1[(\2)/2]",code)
    def shrink(match):
        x = int(match[1])
        assert x%2==0
        return f"[j+{x//2}u]"
    code = re.sub(r"\[j\+(\d+)u\]",shrink,code)
    assert not re.search(r"\b[xyz]\[[^\(]",code)
    assert "uint i [[" not in code
    return code


def method(n,name):
    if name in {"fixed2","fixed3","s4","mps","pair8"}:
        return ct.method(n,name)
    m = n//8
    assert n==m*8
    g = name.startswith("g")
    if g:
        code,ops = bd.specialized(n,"g",tapes())
    else:
        assert name.startswith("s")
        code,ops = bd.bb.strassen(n,3)
    batch = 48 if g else 49
    bcount = 7*batch
    stages = []
    file = name+".metal"
    regs = name[1:]!="3"
    stats = dict(leaf=m,tiles=bcount,products=bcount*m**3,outer_maps=ops*m*m)
    stats["total"] = bcount*m*m*(2*m-1)+stats["outer_maps"]
    if regs:
        mode,*opts = name[1:]
        u,v,unroll,cluster,layout = map(int,opts)
        leaf,mid = rl.kernel(m,batch,mode,u,v,unroll,cluster,layout)
        mid.update(source=file)
        code = leaf+"\n"+packed(code,n,m,layout)
        if mode!="d":
            # Count duplicated A and B forms and the initial add to zero
            # in every accumulator. Each side m/2 has seven dot products.
            h = m//2
            a,c = (5,8) if mode=="s" else (4,7)
            linear = bcount*h*h*(a*(m//(16*u)+m//(16*v))+c)
            stats.update(leaf=h,tiles=bcount*7,products=bcount*7*h**3,
                         inner_maps=linear,init_add=bcount*7*h*h)
            stats["total"] = 2*stats["products"]+linear+stats["outer_maps"]
        else:
            stats["init_add"] = bcount*m*m
            stats["total"] += stats["init_add"]
    else:
        mid = dict(gemm=[m,m,m,batch],buffers=["x","y","z"])
    for group in range(7):
        t = m*m//(1+regs)
        stages.extend([dict(name=f"pack_{group}",threads=t,buffers=["a","b","x","y"],source=file),
                       mid.copy(),dict(name=f"scatter_{group}",threads=t,buffers=["z","out"],source=file)])
    return code,stages,dict.fromkeys("xyz",4*m*m*batch),stats


COHORTS = dict(
    test=("fixed3","g3","ss22241","gs22241","sd22241","gd22241"),
    profile=("fixed3","g3","ss22241","gs22241"),
    wide=("fixed3","g3","ss22142","gs22142","sd22142","gd22142"),
    main=("mps","fixed2","fixed3","s4","ss22142","gs22142","g3","pair8"),
)


def pins():
    files = ct.SOURCES+("balanced_duel.py","check_printed.py","weighted_lita.py",
                        "register_leaf.py","register_trials.py")
    return {name:ct.rd.sg.digest(ct.rd.HERE/name) for name in files} | {
        "circuits":sha256("".join(blocks()).encode()).hexdigest()}


def specification(n,cohort,seed):
    labels = COHORTS[cohort]
    plan = dict(buffers=dict(a="a",b="b",out=4*n*n),methods={},warmups=1,
                order=ct.rd.orders(labels,seed,1) if cohort!="profile" else [list(labels)])
    pool,text,stats,parts = {},{},{},{}
    for label in labels:
        code,stages,space,stats[label] = method(n,label)
        if code:
            text[label+".metal"] = code
        for stage in stages:
            if "source" in stage:
                stage["source"] = label+".metal"
        if cohort=="profile":
            parts[label] = ct.cn.instrument(stages)
        plan["methods"][label] = ct.cg.reserve(pool,space,stages)
    plan["buffers"].update(pool)
    return plan,text,stats,parts


if __name__=="__main__":
    ct.specification,ct.hashes,ct.COHORTS = specification,pins,COHORTS
    ap = ct.ArgumentParser(description=__doc__)
    ap.add_argument("--size",type=int,choices=(512,4096,6144,8192),required=True)
    ap.add_argument("--cohort",choices=COHORTS,required=True)
    ap.add_argument("--directory",type=ct.Path,required=True)
    ap.add_argument("--seed",type=int,required=True)
    a = ap.parse_args()
    if not __debug__:
        ap.error("assertions required")
    n = a.size
    a.directory.mkdir(exist_ok=True,parents=True)
    record = a.directory/f"{a.cohort}-{n}-{a.seed}.json"
    if record.exists():
        ap.error("record already exists")
    d = ct.execute(n,a.cohort,a.seed,n==512)
    tmp = record.with_suffix(".partial")
    with tmp.open("x") as stream:
        ct.json.dump(d,stream,sort_keys=True,indent=2,allow_nan=False)
        stream.write("\n")
    record.hardlink_to(tmp)
    tmp.unlink()
    assert all(r["passed"] and (n>512 or not r["max_abs"]) for r in d["errors"].values())
