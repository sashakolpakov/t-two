"""Native eight by eight FP32 leaves and grouped GPU profiling for both trees."""
from collections import Counter
import json
from pathlib import Path
import subprocess

import cycle_metal as cm
import cycle_control as cc
import cycle_gpu as cg
import rank_duel as rd

NATIVE = """#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float2 dot8(float2 a, float2 b, uint lane) {
    simdgroup_float8x8 x, y, z;
    x.thread_elements()[0]=a.x; x.thread_elements()[1]=a.y;
    y.thread_elements()[0]=b.x; y.thread_elements()[1]=b.y;
    simdgroup_multiply(z,x,y);
    return float2(z.thread_elements()[0],z.thread_elements()[1]);
}

// Coordinates in a register fragment. pos is a vector offset in the 8x8 tile.
inline uint pair_pos(uint pos) {
    return (pos&17u) | ((pos&6u)<<1) | ((pos&8u)>>2);
}
"""

PROBE = """kernel void probe(device const float *a, device float2 *out,
                  uint id [[thread_position_in_grid]]) {
    simdgroup_float8x8 m;
    simdgroup_load(m,a,8);
    out[id]=float2(m.thread_elements()[0],m.thread_elements()[1]);
}
"""


def check_layout(root):
    """Measure the device fragment permutation before compiling a timing plan."""
    root = Path(root)
    plan = dict(buffers=dict(a="a",b="b",out=256),methods=dict(layout=[
        dict(name="probe",threads=32,buffers=["a","out"],source="probe.metal")]),
        warmups=1,order=[])
    (root/"probe.metal").write_text(NATIVE+PROBE)
    (root/"plan.json").write_text(json.dumps(plan))
    import struct
    for name in ("a","b"):
        (root/name).write_bytes(struct.pack("64f",*range(64)))
    subprocess.run([str(root/"driver")],cwd=root,check=True)
    mapping = struct.unpack("64f",(root/"layout.bin").read_bytes())
    pairs = [(i&17)|((i&6)<<1)|((i&8)>>2) for i in range(32)]
    if list(mapping)!=[2*x+j for x in pairs for j in range(2)]:
        raise RuntimeError("Unsupported SIMD matrix layout")
    return pairs


def native_cycle(source):
    # The arithmetic generators stay pinned. Permute only the global
    # loads/stores, so the full pipeline between them uses fragment order.
    assert source.startswith(cm.HEADER)
    assert source.count("uint v=id%16,")==3
    assert source.count("*V+v;")==3
    return NATIVE+source[len(cm.HEADER):].replace(
        "uint v=id%16,", "uint v=pair_pos(2*(id%16))/2,").replace("*V+v;","*V+id%16;")


def native_standard(source):
    # Reorder the intra-tile vector coordinates on the very last map into
    # std_leaf and first map out. Keep the order of the two quadrant digits.
    for width,count in ((4,2),(2,1)):
        tag = f"uint tile = pos/{64//width}u;"
        assert source.count(tag)==count
        coord = "pair_pos(2*(pos%16))/2" if width==4 else "pair_pos(pos%32)"
        source = source.replace(tag,tag+f" uint loc={coord};")
        for old,new in ((f"(pos/{8//width}u)%8u",f"(loc/{8//width}u)%8u"),
                        (f"+pos%{8//width}u;",f"+loc%{8//width}u;")):
            assert source.count(old)==count
            source = source.replace(old,new)
    return NATIVE+source


def driver_source(profile=False):
    source = (rd.HERE/"native_runner.mm").read_text()

    if profile:
        marker = "double start = cb.GPUStartTime, end = cb.GPUEndTime;"
        assert source.count(marker)==1
        source = source.replace(marker,marker+"""
        std::printf("%s %.9f\\n", label.UTF8String, 1000.0*(end-start));""")
    return source


def compile_driver(root, profile=False):
    path = root/"native.mm"
    path.write_text(driver_source(profile))
    assert rd.vg.BUILD[-1]=="native_runner.mm"
    subprocess.run(rd.vg.BUILD[:-1]+[str(path),"-o",str(root/"driver")],check=True)


def group_name(stage):
    name = stage.get("name","mps")
    for prefix in ("io","ax","star","merge","std_map","std_split","std_add"):
        if name.startswith(prefix):
            return prefix
    return name


def instrument(stages):
    """One completion interval per consecutive group of like stages."""
    blocks = []
    for i,s in enumerate(stages):
        s.pop("split_after",None)
        name = group_name(s)
        if i+1==len(stages) or group_name(stages[i+1])!=name:
            s["split_after"] = True
            blocks.append(name)
    return blocks
