"""Tensor-square Strassen with two passes and at most 28 accumulator fragments.

CPU check with Python and NumPy: python3 -B two_pass_digit.py
The Metal source generator never compiles or runs a device program here.

Use low S=(a,a+b,c+d,d), high A'=(a,a+b,c+d,a+d) in BOTH operands.
This changes no addresses in square_digit's float4 layout. Prepare these
bases before packing. A' requires a diagonal partner for d, so it needs
a suitable permutation if implemented by a single SIMD shuffle.

With high products numbered from 1, the first pass forms P1,P3,P4, each
a vector of seven pending low products. Let T=P1+P3+P4 entrywise. Start
the four second-pass accumulators for P7,P5,P2,P6 at T,P3,P4,T. The
result is high D applied to each low product, by linearity in the seven
accumulators. Close low D on the four resulting vectors. This needs
2*7 + 4*6 additions, plus 16 for restoring both digits in registers.
Alternatively leave both D maps in place through an outer decoder and
charge two full-lane difference passes on its final output.

Each output tile reads 12 high input groups per step instead of 8 in one
pass. These are arithmetic prices only. The peak refers to persistent
accumulator fragments, excluding operands, temporaries and compiler spills.
"""
from fractions import Fraction as Q
from itertools import product
import json
import re

import square_digit as sd
from retained_wide import lower

V, J = range(4), range(7)
# High operand group numbers in the packed (a,u,v,w) order.
READS = (((0, 3), (1, 2, 3)), ((1, 2, 3), (0, 1, 2, 3)))


def high(a, b, c, d):
    return a, a+b, c+d, a+d


def transform(x):
    return sd.axis(sd.axis(x, False, sd.S), True, high)


def high_forms(phase, side, raw):
    """First emit high products (1,3,4), then (7,5,2,6)."""
    a, u, v, w = (raw.get(i) for i in V)
    if not phase:
        return (w, a, w-a) if not side else (w, u-w, v-w)
    return (u-w, u, v, v-w) if not side else (v, w-a, a, u)


def expand(phase, side, x):
    """Apply the low three-addition map only on the active high forms."""
    groups = [high_forms(phase, side, {i: x[i,j] for i in READS[phase][side]})
              for j in V]
    for group in zip(*groups, strict=True):
        yield sd.forms(side, True)(*group)


def undo(data):
    return sd.axis(sd.axis(data, True, sd.restore), False, sd.restore)


def close(p, restore):
    out = sd.axis(p, False, sd.D)
    return undo(out) if restore else out


def kernel(n, batch, cluster=4, unroll=1, restore=True):
    """Return the Metal leaf source and its dispatch in square_digit layout."""
    assert n > 0 and n % 32 == 0 and batch > 0 and unroll >= 1
    g, t = n//32, n//8
    cluster = min(g, cluster)
    assert cluster > 0 and g % cluster == 0
    lines = [sd.rl.HEADER, f"""kernel void leaf(device const float4 *x,device const float4 *y,
        device float2 *z,uint id [[thread_position_in_grid]]) {{
    uint g=id/32, lane=id%32;
    uint off=g/{g*g}*{n*n//4}+lane;
    g%={g*g};
    uint row=(g/{cluster})%{g}*4, col=(g%{cluster}+g/{cluster*g}*{cluster})*4;
    x+=off+row*{t*16}; y+=off+col*16;
    z+=(off-lane)*2+lane+(row*{t}+col)*32;"""]
    p = {}
    for i, j in product(range(3), J):
        name = f"p{i}_{j}"
        lines.append(f"float2 {name}=0.0f;")
        p[i,j] = sd.rl.Vec(lines, name)

    def load(phase, side):
        x = {}
        src = "xy"[side]
        ptr = "k" if not side else f"k*{t}"
        for i, j in product(READS[phase][side], V):
            r, c = sd.row(i,j), sd.col(i,j)
            name = f"{src}{r}_{c//2}"
            if c % 2 == 0:
                lines.append(f"float4 {name}={src}[({ptr}+{r*t+c})*16];")
            x[i,j] = sd.rl.Vec(lines, name+(".zw" if c%2 else ".xy"))
        return x

    for phase in range(2):
        if phase:
            # Reuse all 21 accumulators and create just seven more.
            for j in J:
                lines.append(f"p0_{j}+=p1_{j};")
                lines.append(f"p0_{j}+=p2_{j};")
                lines.append(f"float2 p3_{j}=p0_{j};")
                p[3,j] = sd.rl.Vec(lines, f"p3_{j}")
        lines.append(f"#pragma unroll {unroll}")
        lines.append(f"for (uint k=0; k<{t}; k+=4) {{")
        x = expand(phase, 0, load(phase, 0))
        y = expand(phase, 1, load(phase, 1))
        for i, (a, b) in enumerate(zip(x, y, strict=True)):
            for j in J:
                lines.append(f"mac(p{i}_{j},{a[j].name},{b[j].name});")
        lines.append("}")
    assert sum(s.startswith("float2 w") for s in lines) == 66
    start = len(lines)
    out = close(p, restore)
    assert len(lines)-start == (40 if restore else 24)
    for i, j in product(V, repeat=2):
        index = sd.row(i,j)*t+sd.col(i,j)
        lines.append(f"z[{index*32}]={out[i,j].name};")
    lines.append("}")
    return "\n".join(lines), dict(name="leaf", source="leaf.metal",
                                threads=32*g*g*batch, buffers=["x","y","z"])


def bill(k, rank, n, outer, shared=True, restore=True):
    """outer is the entire outer-map bill, including the k^2 factor.

    shared=False forms both input bases after packing each rank product.
    With restore=False the caller must implement the external output map.
    """
    assert k > 0 and k % 32 == n % k == 0 and rank > 0
    groups = rank*(k//32)**2
    steps = groups*(k//32)
    products = 49*512*steps
    maps = 64*(66*steps+(54 if restore else 38)*groups)
    front = 4*(n*n if shared else rank*k*k)
    back = 0 if restore else 2*n*n
    return dict(products=products, inner_maps=maps, basis_adds=front+back,
                leaf=k//4, tiles=rank*49, total=outer+2*products+maps+front+back)


def symbolic():
    """Verify every one of the 16^3 ordered coefficients."""
    cells = list(product(V, repeat=2))
    def arm(side, unit):
        x = transform({key: int(key == unit) for key in cells})
        return [list(expand(phase, side, x)) for phase in range(2)]

    left = {cell: arm(0, cell) for cell in cells}
    right = {cell: arm(1, cell) for cell in cells}
    for u, v in product(cells, repeat=2):
        p = {}
        for phase in range(2):
            if phase:
                for j in J:
                    p[0,j] = p[3,j] = p[0,j]+p[1,j]+p[2,j]
            for i in range(3+phase):
                for j in J:
                    p[i,j] = p.get((i,j), 0)+left[u][phase][i][j]*right[v][phase][i][j]
        got = close(p, True)
        assert got == undo(close(p, False))
        for out in cells:
            expected = int(sd.row(*u) == sd.row(*out) and
                           sd.col(*u) == sd.row(*v) and sd.col(*v) == sd.col(*out))
            assert got[out] == expected
    return len(cells)**3


def source_check(restore):
    """Replay the emitted arithmetic and load offsets with scalar multiples
    of the 8x8 identity. Include two inner iterations and all four tile sites.
    """
    source, dispatch = kernel(64, 2, cluster=2, restore=restore)
    assert dispatch["threads"] == 256
    assert source.count("float2 p") == 28
    assert source.count("mac(p") == 49
    body = source.split("z+=(off-lane)*2+lane+(row*8+col)*32;")[1]
    parts = re.split(r"#pragma unroll 1\nfor \(uint k=0; k<8; k\+=4\) \{\n|\}", body)
    assert len(parts) == 6
    assert [part.count("float4 ") for part in (parts[1], parts[3])] == [10, 14]
    assert parts[2].count("+=") == 14
    assert parts[4].count("float2 w") == (40 if restore else 24)

    def raw(side, r, c):
        return (5*r+7*c+(2*side+1)*r*c+17*side) % 23 - 11

    def pack(side):
        packed = [None]*64
        for r, c in product((0, 4), repeat=2):
            vals = transform({(i,j): raw(side, r+sd.row(i,j), c+sd.col(i,j))
                              for i, j in product(V, repeat=2)})
            for (i,j), value in vals.items():
                packed[8*(r+sd.row(i,j))+c+sd.col(i,j)] = value
        return packed
    x, y = map(pack, (0, 1))
    for row, col in product((0, 4), repeat=2):
        reg, out = {}, {}
        def run(code, k=0):
            for stmt in code.strip().splitlines():
                if m := re.fullmatch(r"float4 (\w+)=([xy])\[\((k|k\*8)\+(\d+)\)\*16\];", stmt):
                    name, src, ptr, offset = m.groups()
                    loc = int(offset)+(8*row if src == "x" else col)+(k if ptr == "k" else 8*k)
                    assert loc % 2 == 0
                    reg[name+".xy"], reg[name+".zw"] = (x if src == "x" else y)[loc:loc+2]
                elif m := re.fullmatch(r"float2 (p\w+)=(0\.0f|p\w+);", stmt):
                    reg[m[1]] = 0 if m[2] == "0.0f" else reg[m[2]]
                elif m := re.fullmatch(r"float2 (w\d+)=([\w.]+)([+-])([\w.]+);", stmt):
                    reg[m[1]] = reg[m[2]]+(1 if m[3] == "+" else -1)*reg[m[4]]
                elif m := re.fullmatch(r"mac\((\w+),([\w.]+),([\w.]+)\);", stmt):
                    reg[m[1]] += reg[m[2]]*reg[m[3]]
                elif m := re.fullmatch(r"(p\w+)\+=(p\w+);", stmt):
                    reg[m[1]] += reg[m[2]]
                elif m := re.fullmatch(r"z\[(\d+)\]=(\w+);", stmt):
                    assert int(m[1])%32 == 0
                    r, c = divmod(int(m[1])//32, 8)
                    out[2*(r//2)+c//2, 2*(r%2)+c%2] = reg[m[2]]
                else:
                    raise AssertionError(stmt)
        for index, code in enumerate(parts[:5]):
            for k in ((0,4) if index%2 else (0,)):
                run(code, k)
        assert len(out) == 16
        if not restore:
            out = undo(out)
        for (i,j), val in out.items():
            assert val == sum(raw(0, row+sd.row(i,j), h)*raw(1, h, col+sd.col(i,j))
                              for h in range(8))
    return 64


# Gates are the same batched (16,18,20) and unbatched (28,30,32)
# certificates as basis_bounds.py. Use that checker for the outer tensors.
BASES = {16:(2234,16457), 18:(3028,22187), 20:(3990,29111),
         28:(9838,70965), 30:(11880,85539), 32:(14186,101979)}
PIECES = {20:(10240,14312), 28:(14312,15360), 30:(15360,16224),
          32:(16224,16256,16384,20480)}


def endpoints(restore):
    """Compare against the free-map floor-128 bound at every n >= 10240.

    Choose r so q=n/2^r lies in [10240,20480), and the indicated b.
    Pad to 2^r*b*k, k=max(512,4*ceil(q/(4b))). Use r binary levels,
    the lift, then this two-pass leaf with useful-only partial panels of 8.
    Normalizing by 7^r costs at most another 6(bk)^2 for the binary maps.
    Since k is divisible by four, ceil(k/32) <= k/32+7/8.

    F128(q) = (7/4)^6 min(q/32-1, (7/4)max(255,q/64-1)).
    On the two slopes the numerator divided by q^3 decreases while
    F128(q)/q increases. On the plateau the ratio is convex (a positive
    sum of q, 1, 1/q and 1/q^2), or decreasing where K is constant.
    The endpoints include both corners of F and the K switch at 16256.
    """
    result = []
    for b, corners in PIECES.items():
        rank, gates = BASES[b]
        for q in corners:
            K = max(Q(512), Q(q,b)+4)
            F = Q(7,4)**6*min(Q(q,32)-1, Q(7,4)*max(255,Q(q,64)-1))
            assert F == lower(q, 128)
            C = Q(447 if restore else 383, 64)
            a = 10 if restore else 12
            price = K*K*(gates+a*b*b+rank*(Q(425,256)*K+C))
            saving = 1-price/(q*q*F)
            assert saving >= Q(358 if restore else 367, 10000)
            result.append(dict(b=b, q=q, saving=str(saving)))
    return result


def check():
    answer = dict(coefficients=symbolic(), cases=[])
    for restore in (True, False):
        tests = source_check(restore)
        samples = []
        for b in (16, 18, 20):
            rank, gates = BASES[b]
            n = b*512
            price = bill(512, rank, n, gates*512**2, restore=restore)
            assert price["total"] == ((gates+(4 if restore else 6)*b*b)*512**2+
                                      rank*128**2*(98*128+66*16+(54 if restore else 38)))
            free = lower(n,128)*n*n
            assert free.denominator == 1
            samples.append(dict(n=n, free_maps=int(free), **price))
        answer["cases"].append(dict(restore=restore, replay_entries=tests,
                                    samples=samples, checkpoints=endpoints(restore)))
    return answer


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    print(json.dumps(check(), indent=2, sort_keys=True))
