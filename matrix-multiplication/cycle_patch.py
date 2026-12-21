"""Schedule the six-label product in 2x2 patches of (p0, p1).

For fixed p2,p3 the four consecutive threadgroups share two a0 planes
and two a1 planes. Each plane is an M by M array of point tiles. Only
the right stars and the two first projections need a second p0 slice.
Keep the original row/column reductions and serial test merges intact.
"""
import cycle_metal as cm


def replace(text, old, new, count=1):
    """Fail explicitly if the base generator's indexing changes."""
    if text.count(old) != count:
        raise ValueError(f"unexpected cycle_metal source near {old!r}")
    return text.replace(old, new)


def patch_source(code, m, binary):
    # One right-star launch fills [j0, j1, other, p4, p5]. The base
    # unpacker puts the leading pair 2*j0+j1 into p1 (M >= 4).
    for omit in (2, 3):
        old = cm.star(m, omit)
        new = replace(old, """    uint p0=params[0];
    p1+=params[1];""", """    uint p0=params[0]+p1/2u;
    p1=params[1]+p1%2u;""")
        code = replace(code, old, new)

    # Threadgroup order [p2, p3, j0, j1]. The output f instead packs
    # [j0, j1, p2, p3], so each j0 gives a contiguous original slab.
    old = cm.product(m, binary)
    new = replace(old, """    uint lane=id%32, group=(id/32)%8, f=id/256, p0=params[0];
    uint j1=f/(M*M), p1=j1+params[1], p2=(f/M)%M, p3=f%M;""",
                  """    uint lane=id%32, group=(id/32)%8;
    uint pairIndex=(id/256u)%4u, plane=id/1024u;
    uint j0=pairIndex/2u, j1=pairIndex%2u;
    uint p0=params[0]+j0, p1=params[1]+j1, p2=plane/M, p3=plane%M;
    uint f=pairIndex*M*M+plane;""")
    new = replace(new, """    uint i=f*stride+offset, j=((params[2]*M+p2)*M+p3)*stride+offset;
    uint k=(j1*M+p3)*stride+offset, l=(j1*M+p2)*stride+offset;""",
                  """    uint i=(j1*M*M+plane)*stride+offset;
    uint j=((params[2]+j0)*M*M+plane)*stride+offset;
    uint k=(pairIndex*M+p3)*stride+offset, l=(pairIndex*M+p2)*stride+offset;""")
    code = replace(code, old, new)

    # The two merges can write the same destination, particularly when
    # p0 is the free digit. Retain their original order and change only
    # the base of the read-only projection by the local p0 slice.
    return replace(code, "    uint p0=params[0], lane=id%V;", """
    uint p0=params[0], lane=id%V;
    w += (p0%2u)*2u*M*M*M*V;""", count=8)


def build(t, binary):
    """Return Metal (including cm.HEADER), native runner stages and bytes."""
    if cm.rows_per_batch(t, binary) % 2:
        raise ValueError("the paired schedule needs an even p0 strip length")
    code, stages, space = cm.build(t, binary)
    code = patch_source(code, t+2, binary)
    for name in ("b2", "b3", "w4", "w5"):
        space[name] *= 2
    paired = []
    for stage in stages:
        if stage["name"] in ("star2", "star3", "multiply8"):
            if stage["params"][0] % 2:
                continue
            stage["threads"] *= 2
        paired.append(stage)
    return code, paired, space
