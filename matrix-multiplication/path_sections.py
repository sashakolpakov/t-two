"""Matched Metal comparison of signed side-four terms and their polarization.

All four-term rotations get specialized at shader generation time. Python
generates independent input blocks and verifies every returned entry.
"""
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory
import argparse
import json
import subprocess

import numpy as np

from check_polarization import PATH, address
from path_oracle import inputs, reference

HERE = Path(__file__).resolve().parent
LIMIT = 2e-6


def incidence(lines,rotations,slot):
    """Digitwise signed transpose, emitted as explicit float2 differences."""
    prefix = "row" if slot==0 else "col"
    names = [f"{prefix}{g}" for g in range(3**len(rotations))]
    for i,rot in enumerate(reversed(rotations)):
        columns = [[] for _ in names]
        h = 3**i
        for g in range(len(names)):
            if g//h%3:
                continue
            for x,z in zip(PATH[(slot+rot)%3],PATH[(2+rot)%3],strict=True):
                src = names[g+(abs(x)-1)*h]
                columns[g+(abs(z)-1)*h].append(("+" if z>0 else "-")+src)
        names = [f"{prefix}_{i}_{j}" for j in range(len(names))]
        for name,args in zip(names,columns,strict=True):
            assert len(args) in (1,2)
            lines.append(f"float2 {name}={''.join(args).lstrip('+')};")
    return names


def kernel(name,rotations,mixed):
    k = len(rotations)
    groups = 3**k
    lines = [f"""kernel void {name}(device const float4 *ab, device float2 *out,
          constant uint &start, uint gid [[thread_position_in_grid]],
          ushort lane [[thread_index_in_simdgroup]]) {{
    ushort base=lane&16, i=(lane&15)/4, j=lane%4;
    ushort r=base+4*i, c=base+4*j+2;
    uint pos=start+gid/{16}*{16*groups};"""]
    # Each lane holds two entries from one row of A or one column of B.
    for g in range(groups):
        lines.extend([
            f"float4 u{g}=ab[pos+{16*g}+(lane&15)];",
            f"float3 l{g}=float3(u{g}.xy,u{g}.x-u{g}.y);",
            f"float3 h{g}=float3(u{g}.zw,u{g}.z-u{g}.w);"])
        for dest,src in (("x","r"),("y","c")):
            for j in range(4):
                var = "h" if j%2 else "l"
                lines.append(f"float3 {dest}{g}_{j}=simd_shuffle({var}{g},ushort({src}+{j//2}));")
        if mixed:
            lines.extend([
                f"float3 p{g}=l{g}*h{g};",
                f"p{g}+=simd_shuffle_xor(p{g},ushort(1));",
                f"float2 v{g}=p{g}.xx-p{g}.yz;",
                f"float2 row{g}=simd_shuffle(v{g},r);",
                f"float2 col{g}=simd_shuffle(v{g},c);"])
    if mixed:
        rows,cols = [incidence(lines,rotations,t) for t in (0,1)]

    sums = [[] for _ in range(groups)]
    for word in product(range(4),repeat=k):
        (x,s),(y,t),(z,u) = [address(rotations,word,i) for i in range(3)]
        if mixed:
            op = "+" if s*t>0 else "-"
            for j in (0,2):
                sums[z].append((u,f"(x{x}_{j}{op}y{y}_{j+1})",f"(x{x}_{j+1}{op}y{y}_{j})"))
        else:
            for j in range(4):
                sums[z].append((s*t*u,f"x{x}_{j}",f"y{y}_{j}"))
    for g,terms in enumerate(sums):
        for index,(sign,x,y) in enumerate(terms):
            if sign<0:
                x = "-"+x
            if index==0:
                lines.append(f"float3 d{g}={x}*{y};")
            else:
                lines.append(f"d{g}=fma({x},{y},d{g});")
        correction = f"-{rows[g]}-{cols[g]}" if mixed else ""
        lines.append(f"out[pos+{16*g}+(lane&15)]=d{g}.xx-d{g}.yz{correction};")
    return "\n    ".join(lines)+"\n}\n"


def shaders(k,n):
    lines = ["#include <metal_stdlib>\nusing namespace metal;\n"]
    methods = {"plain":[],"mixed":[]}
    for i,rot in enumerate(product(range(3),repeat=k)):
        for name,stages in methods.items():
            label = name+"_"+"".join(map(str,rot))
            lines.append(kernel(label,rot,name=="mixed"))
            stages.append(dict(source="run.metal",name=label,threads=16*n,buffers=["a","out"],
                               params=[16*n*3**k*i]))
    return "".join(lines).encode(),methods


def digest(file):
    h = sha256()
    with file.open("rb") as f:
        for blob in iter(lambda:f.read(262144),b""):
            h.update(blob)
    return h.hexdigest()


def prepare(root,k,n,integer,seed):
    """Inputs are pre-packed once and shared by both dispatches."""
    m = 3**k
    with (root/"ab").open("wb") as data,(root/"ref").open("wb") as ref:
        for i,rot in enumerate(product(range(3),repeat=k)):
            for h in range(0,n,512):
                a,b = inputs(min(512,n-h),rot,seed+10000*i+h,integer)
                packed = np.empty((len(a),m,4,4,4),dtype="f4")
                for j,x in enumerate((a,b.swapaxes(-1,-2))):
                    packed[:,:,:,2*j:2*j+2,:] = x.transpose(0,1,3,4,2).reshape(len(a),m,4,2,4)
                packed.tofile(data)
                reference(a,b,rot).transpose(0,1,3,4,2).tofile(ref)
    assert (root/"ab").stat().st_size==(root/"ref").stat().st_size==n*m*m*256


def verify(root,name,n,k,integer):
    path = root/(name+".bin")
    size = n*3**k*32
    assert path.stat().st_size==size*3**k*4
    errors = {}
    with path.open("rb") as f,(root/"ref").open("rb") as oracle:
        for rot in product(range(3),repeat=k):
            num,den,worst = 0.,0.,0.
            for off in range(0,size,65536):
                take = min(size-off,65536)
                res = np.fromfile(f,dtype="f4",count=take)
                ref = np.fromfile(oracle,dtype="f8",count=take)
                if not np.all(np.isfinite(res)):
                    raise ArithmeticError(("nonfinite",name,rot))
                err = res-ref
                num += float(np.sum(err*err))
                den += float(np.sum(ref*ref))
                worst = max(worst,float(abs(err).max()))
            rel = (num/den)**0.5
            if not rel<=LIMIT or (integer and worst!=0):
                raise ArithmeticError((name,k,rot,rel,worst))
            errors["".join(map(str,rot))] = dict(relative_frobenius=rel,max_abs=worst)
    return dict(entries=size*3**k,sha256=digest(path),errors=errors)


def run(root,k,n,integer,repeats):
    seed = 801003+k+2*integer
    prepare(root,k,n,integer,seed)
    code,methods = shaders(k,n)
    order = []
    rng = Random(seed)
    for _ in range(repeats//2):
        labels = list(methods)
        rng.shuffle(labels)
        order.extend([labels,labels[::-1]])
    # The native plan requires a and b. The actual input ab interleaves
    # operands, so b only holds a four-byte unused placeholder.
    plan = dict(methods=methods,buffers=dict(a="ab",b=4,out=n*9**k*128),
                order=order,warmups=1 if integer else 3)
    (root/"run.metal").write_bytes(code)
    (root/"plan.json").write_text(json.dumps(plan))
    subprocess.run([str(root/"driver")],cwd=root,check=True)
    result = json.loads((root/"results.json").read_bytes())
    result.update(k=k,groups_per_rotation=n,seed=seed,integer=integer,
                  inputs={path:digest(root/path) for path in ("ab","ref","run.metal")},
                  accuracy={name:verify(root,name,n,k,integer) for name in methods})
    for key in ("samples_ms","submit_ms"):
        result["median_"+key] = {name:median(seq) for name,seq in result[key].items()}
    print(k,n,result["median_samples_ms"],flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--rounds",type=int,default=24)
    args = ap.parse_args()
    if args.rounds<2 or args.rounds%2 or not __debug__:
        ap.error("enable assertions and use a positive even number of rounds")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        names = ("native_runner.mm","path_oracle.py","path_sections.py","check_polarization.py",
                 "shear_potential.py","path_shear.py","interleaved.py")
        hashes = {p:digest(HERE/p) for p in names}
        build = ["clang++","-std=c++17","-O2","-fobjc-arc","-framework","Foundation",
                 "-framework","Metal","-framework","MetalPerformanceShaders","native_runner.mm"]
        subprocess.run(build+["-o",str(root/"driver")],cwd=HERE,check=True)
        report = dict(sources=hashes,build=build,numpy=np.__version__,threshold=LIMIT,
                      start=datetime.now(timezone.utc).isoformat(),
                      scope="Side-four encoded paths, balanced rotations, FP32",cases=[],integer=[])
        for k,n in [(1,12288),(2,2048)]:
            report["integer"].append(run(root,k,16,True,2))
            report["cases"].append(run(root,k,n,False,args.rounds))
        assert all(digest(HERE/x)==v for x,v in hashes.items())
        report["end"] = datetime.now(timezone.utc).isoformat()
        with args.output.open("x") as f:
            json.dump(report,f,sort_keys=True,indent=2)
            f.write("\n")


if __name__=="__main__":
    main()
