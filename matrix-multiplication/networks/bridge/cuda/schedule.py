"""Logical paths, scalar counts and linear maps for one signed split."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/"sparse"))
import bsr_cuda as bsr  # Sets both TF32 overrides before loading CuPy.

SEEDS = bsr.SEEDS
PAIRS = (("direct", "shared"), ("independent", "shared"), ("direct", "independent"))
DENSE = (512, 1024, 2048, 4096, 8192)
CYCLE = (512, 1024)
LIMIT = 3e-5


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def geometry(q, seed):
    if q == 1:
        return [(0, 0)], [(0, 0)], [(0, 0)], [[(0, 0, 0)]]
    assert q == 16
    return bsr.geometry(q, seed)


def trials(dense, cycle):
    for q, widths in ((16, cycle), (1, dense)):
        for w in widths:
            for seed in SEEDS:
                pairs = PAIRS if q == 16 else PAIRS[:1]
                for pair in pairs if seed == SEEDS[0] else reversed(pairs):
                    yield q, w, seed, pair


def orders(seed, pair):
    return [[pair[bsr.METHODS.index(m)] for m in row] for row in bsr.orders(seed)]


def plan(q, w, seed, method):
    """Slots are full matrices for direct and groups of seven tiles otherwise."""
    assert method in ("direct", "independent", "shared") and w > 0 and w % 2 == 0
    a, b, c, groups = geometry(q, seed)
    paths = [path for group in groups for path in group]
    assert len(a) == len(b) and [o for _, _, o in groups[0]] == list(range(len(c)))
    independent = method == "independent"
    signed = method != "direct"
    sources = [(i, i) for i in range(len(a))]
    second = [-1] * len(c)
    if independent:
        sources = [(l, r) for l, r, _ in paths]
        for i, (_, _, o) in enumerate(paths):
            if i >= len(c):
                assert second[o] < 0
                second[o] = i
    passes = []
    first = 0
    for t, group in enumerate(groups):
        slots = [(j, j, j) for j in range(first, first + len(group))] if independent else group
        passes.append(dict(slots=slots, add=bool(t and not independent)))
        first += len(group)
    z_slots = len(paths) if independent else len(c)
    return dict(method=method, width=w, half=w//2, gates=7 if signed else 1,
                sources=sources, second=second, z_slots=z_slots, passes=passes)


def counts(p):
    """Count dot products, both preparation maps, recovery and both types of merge."""
    signed = p["gates"] == 7
    u = p["half"] if signed else p["width"]
    dots = sum(len(step["slots"]) for step in p["passes"]) * p["gates"] * u*u
    additions = dots * (u-1)
    additions += sum(len(s["slots"]) for s in p["passes"] if s["add"]) * p["gates"] * u*u
    slots = 0
    if signed:
        additions += (10*len(p["sources"]) + 8*p["z_slots"]) * u*u
        additions += sum(other >= 0 for other in p["second"]) * p["width"]**2
        slots = 2*len(p["sources"]) + p["z_slots"]
    return dict(products=dots*u, additions=additions, ops=dots*u + additions,
                workspace_bytes=slots * 7*u*u*4)


def required_bytes(q, w, seed, pair):
    a, b, c, _ = geometry(q, seed)
    resident = 4*w*w*(len(a) + len(b) + len(c))
    reference = 8*w*w*len(c)
    workspace = max(counts(plan(q, w, seed, m))["workspace_bytes"] for m in pair)
    # Temporary FP64 operands, product and differences, plus allocator/library headroom.
    return resident + reference + workspace + 6*8*w*w + 2*bsr.GIB


def encode(u, v, s, z):
    """Left and right maps applied to the same row-major four quadrants."""
    return ((u+z, s+z, u, z, u+v, s-u, v-z),
            (u+z, u, v-z, s-u, z, u+v, s+z))


def decode(a, b, d, e, f, g, h):
    return (a+e-f+h, d+f, b+e, a-b+d+g)


class _Expression(str):
    """Use the same expression tree for NumPy and generated CUDA statements."""
    def __add__(self, other):
        return _Expression(f"({self}+{other})")

    def __sub__(self, other):
        return _Expression(f"({self}-{other})")


def kernel():
    left, right = encode(*map(_Expression, "uvsz"))
    out = decode(*map(_Expression, "abdefgh"))

    def stores(name, expressions):
        return "\n    ".join(f"{name}[{i}*S] = {value};" for i, value in enumerate(expressions))

    return r"""
extern "C" __global__ void prepare(const float* a, const float* b, float* x, float* y,
                                    const int2* sources, int k) {
    const long long S = (long long)k*k;
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    const int j = (i/k)*(2*k) + i%k;
    const int n = blockIdx.y;
    const int2 ids = sources[n];
    a += ids.x*4*S+j;
    b += ids.y*4*S+j;
    x += n*7*S+i;
    y += n*7*S+i;
    float u=a[0], v=a[k], s=a[2*S], z=a[2*S+k];
    LEFT_STORES
    u=b[0]; v=b[k]; s=b[2*S]; z=b[2*S+k];
    RIGHT_STORES
}

__device__ __forceinline__ float4 recover_one(const float* t, long long S) {
    const float a=t[0], b=t[S], d=t[2*S], e=t[3*S], f=t[4*S], g=t[5*S], h=t[6*S];
    return make_float4(QUADRANTS);
}

extern "C" __global__ void recover(const float* z, float* c, const int* second, int k) {
    const long long S = (long long)k*k;
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    const int n = blockIdx.y;
    float4 v = recover_one(z+n*7*S+i,S);
    const int other = second[n];
    if (other >= 0) {
        float4 w = recover_one(z+other*7*S+i,S);
        v.x+=w.x; v.y+=w.y; v.z+=w.z; v.w+=w.w;
    }
    c += n*4*S + (i/k)*(2*k) + i%k;
    c[0]=v.x; c[k]=v.y; c[2*S]=v.z; c[2*S+k]=v.w;
}
""".replace("LEFT_STORES", stores("x", left)).replace("RIGHT_STORES", stores("y", right)).replace(
        "QUADRANTS", ", ".join(out))


def plan_hash(plans):
    return digest(json.dumps(plans, sort_keys=True, separators=(",", ":")).encode())


def inputs(np, q, w, seed):
    """Generate A then B in exactly the same sequence as the M5 runner."""
    rng = np.random.default_rng(seed)
    for blocks in geometry(q, seed)[:2]:
        yield rng.standard_normal((len(blocks), w, w), dtype="f4")
