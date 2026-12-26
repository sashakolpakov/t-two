"""Generate paired MPS plans for a dense square or the permuted 16-cycle."""
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
MM = HERE.parents[2]
sys.path[:0] = [str(MM),str(MM/"networks"/"sparse")]
import bsr_cuda as bsr
import deferred_validation

SEEDS = bsr.SEEDS
DENSE = (512,1024,2048,4096,8192)
CYCLE = (512,1024)
PAIRS = (("direct","shared"),("independent","shared"),("direct","independent"))
MIB = 2**20
LIMIT = 3e-5
BUILD = ["clang++","-std=c++17","-O2","-fobjc-arc","-framework","Foundation",
         "-framework","Metal","-framework","MetalPerformanceShaders","native.mm","-o","driver"]


def digest(data):
    return sha256(data).hexdigest()


def payload(item):
    return json.dumps(item,sort_keys=True,separators=(",",":")).encode()


def driver_source():
    """Add bounded byte offsets and a controlled beta flag to the archived replay driver."""
    text = deferred_validation.driver_source()
    changes = [
        ("matrix(Buffer buffer, NSUInteger rows", "matrix(Buffer buffer, NSUInteger offset, NSUInteger rows"),
        ("check(buffer.length / sizeof(float)", "check(offset <= buffer.length && (buffer.length-offset) / sizeof(float)"),
        ("initWithBuffer:buffer descriptor:desc", "initWithBuffer:buffer offset:offset descriptor:desc"),
        ("makeGemm(id<MTLDevice> device, NSArray *shape,", "makeGemm(id<MTLDevice> device, NSDictionary *stage,"),
        ("check(shape.count == 4", '''NSArray *shape = stage[@"gemm"];
    NSArray *offsets = stage[@"offsets"];
    check(offsets.count == 3, @"Expected three byte offsets");
    check(shape.count == 4'''),
        ("resultRows:m resultColumns:n interiorColumns:k];", '''transposeLeft:NO transposeRight:NO resultRows:m resultColumns:n interiorColumns:k
                   alpha:1.0 beta:([stage[@"add"] boolValue] ? 1.0 : 0.0)];'''),
        ('makeGemm(device, stage[@"gemm"], args)', 'makeGemm(device, stage, args)')]
    for i in range(3):
        changes.append((f"matrix(args[{i}], ",f"matrix(args[{i}], [offsets[{i}] unsignedIntegerValue], "))
    for old,new in changes:
        if text.count(old)!=1:
            raise RuntimeError("Native runner has changed at "+old)
        text = text.replace(old,new)
    return text


def geometry(q,seed):
    if q==1:
        return [(0,0)],[(0,0)],[(0,0)],[[(0,0,0)]]
    return bsr.geometry(q,seed)


def counts(q,w):
    k = w//2
    a,b,d,t = (1,1,1,1) if q==1 else (2*q,2*q,3*q,4*q)
    direct = (2*t*w-d)*w*w
    signed = (14*t*k+5*(a+b)+d)*k*k
    repeated = (14*t*k+15*t-4*d)*k*k
    assert repeated-signed == 5*(3*t-a-b-d)*k*k
    result = {}
    for name,p,ops,slots in [("direct",t*w**3,direct,0),("shared",7*t*k**3,signed,a+b+d),
                             ("independent",7*t*k**3,repeated,3*t)]:
        result[name] = dict(products=p,additions=ops-p,ops=ops,workspace_bytes=28*slots*k*k)
    if q!=1:
        old = bsr.counts(q,k)
        assert old["direct_ops"]==direct and old["signed_ops"]==signed
    return result


def metal(w,paths,d):
    """Single-step Strassen. Four outputs and seven operands per position."""
    def literal(values):
        return "{"+",".join(str(v) for v in values)+"}"
    extra = [-1]*d
    for index,(_,_,o) in enumerate(paths):
        if index < d:
            assert index == o
        else:
            assert extra[o]<0
            extra[o] = index
    return f"""#include <metal_stdlib>
using namespace metal;
constant uint W={w}, K={w//2}, F=W*W, S=K*K;
constant uint left_id[]={literal([l for l,_,_ in paths])};
constant uint right_id[]={literal([r for _,r,_ in paths])};
constant int other[]={literal(extra)};
""" + r"""
kernel void prepare(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                    device float *x [[buffer(2)]], device float *y [[buffer(3)]],
                    constant uint &separate [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    uint n=gid/S, i=gid%S, j=i/K*W+i%K;
    uint lo=K*W;
    a += (separate ? left_id[n] : n)*F + j;
    b += (separate ? right_id[n] : n)*F + j;
    x += n*7*S+i;
    y += n*7*S+i;
    float u=a[0],v=a[K],s=a[lo],z=a[lo+K];
    x[0]=u+z; x[S]=s+z; x[2*S]=u; x[3*S]=z;
    x[4*S]=u+v; x[5*S]=s-u; x[6*S]=v-z;
    u=b[0]; v=b[K]; s=b[lo]; z=b[lo+K];
    y[0]=u+z; y[S]=u; y[2*S]=v-z; y[3*S]=s-u;
    y[4*S]=z; y[5*S]=u+v; y[6*S]=s+z;
}
inline float4 decode(device const float *p) {
    float a=p[0],b=p[S],d=p[2*S],e=p[3*S],f=p[4*S],g=p[5*S],h=p[6*S];
    return float4(a+e-f+h,d+f,b+e,a-b+d+g);
}
kernel void recover(device const float *products [[buffer(0)]],device float *c [[buffer(1)]],
                    constant uint &separate [[buffer(2)]],uint gid [[thread_position_in_grid]]) {
    uint n=gid/S,i=gid%S;
    float4 v=decode(products+n*7*S+i);
    if(separate && other[n]>=0) v+=decode(products+uint(other[n])*7*S+i);
    c += n*F+i/K*W+i%K;
    c[0]=v.x; c[K]=v.y; c[K*W]=v.z; c[K*W+K]=v.w;
}
"""


def plan(q,w,seed,pair):
    assert w%32==0 and pair in PAIRS and (q==16 or (q==1 and pair==PAIRS[0]))
    a,b,d,groups=geometry(q,seed)
    paths=sum(groups,[])
    count=len(paths)
    assert len(a)==len(b)
    k=w//2
    buffers=dict(a="a",b="b",out=len(d)*w*w*4)
    slots=(count,)*3 if "independent" in pair else (len(a),len(b),len(d))
    buffers.update({key:n*7*k*k*4 for key,n in zip("xyz",slots,strict=True)})
    commands={}
    for method in pair:
        signed=method!="direct"
        independent=method=="independent"
        u,batch=(k,7) if signed else (w,1)
        steps=[]
        if signed:
            steps.append(dict(name="prepare",source="signed.metal",buffers=list("abxy"),
                              threads=(count if independent else len(a))*k*k,params=[int(independent)]))
        for index,path in enumerate(paths):
            ids=(index,)*3 if independent else path
            steps.append(dict(gemm=[u,u,u,batch],offsets=[j*4*u*u*batch for j in ids],
                              add=not independent and index>=len(d),
                              buffers=list("xyz") if signed else ["a","b","out"]))
        if signed:
            steps.append(dict(name="recover",source="signed.metal",buffers=["z","out"],
                              threads=len(d)*k*k,params=[int(independent)]))
        commands[method]=steps
    order=[[pair[bsr.METHODS.index(m)] for m in r] for r in bsr.orders(seed)]
    schedule=dict(buffers=buffers,methods=commands,warmups=2,order=order)
    return schedule,metal(w,paths,len(d)),dict(a=len(a)*w*w*4,b=len(b)*w*w*4,
                                         **{k:v for k,v in buffers.items() if k not in "ab"})
