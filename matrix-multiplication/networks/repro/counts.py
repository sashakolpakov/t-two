"""Count real scalar operations in the four exported D2 and HS2 CUDA plans.

Run python3 -B -S counts.py --plans plans from the directory containing
the extracted plans. Only the standard library is needed. Each row prices
one complete product by each method. Savings are HS2 minus D2, with HS2
as the denominator for percentages. No CUDA program is compiled or run.

Count binary + and - (including compound stores) as emitted. In particular
an addition of a negated term counts as one addition. Signs, copies and
address arithmetic are free. A nonunit scaling costs one multiplication.
Each classical length-k dot product costs k products and k-1 additions.
These are algorithmic costs, independent of library instruction selection.
"""
import argparse
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
import sys


# SHA-256 of plan.json, d2.cu and hs2.cu in that order, from the original
# cuda-trials and cuda-scaling records. Verify the schedules as well as the
# counts: a changed address or coefficient need not change the operation bill.
FILES = ("plan.json", "d2.cu", "hs2.cu")
DIGESTS = {
    10240: (
        "c8e07cd41e60f9ab6a170a77d78777e3cf5073056cd4fb35050385e8509bc8aa",
        "4dfc282beaf0b9ffedc95bec453ad65c8f1f5f361f9193c55fd7ebe918b1d28e",
        "b7cb74b082b365685244f27863532c928341e4951da8d9e9800997bbd1ca78ef",
    ),
    20480: (
        "cfe81b53151a96606480a7a9e0eb26cfd4edcc438f17935193eb9817d75ca38c",
        "0ba43f82db79979077ebb5cdfea4ac40e9e098efaa1bd3d5298402af4de4f01f",
        "21b6feba93447dbe7235463d326ca4fee885c254b73b33acd48bf4ce4cc7774f",
    ),
    30720: (
        "08ad425fbd948a977c67fd63e08eff9581f64d63c2537ec505246a5d4113f68c",
        "d731696b0a60617d6cfd8bda9f515fc2637c23a667b2c10babe752670ed28a7f",
        "c24144700fd7a4b86892c61092b150b19f580b08f4e7a85802b4c7fb3bb54984",
    ),
    40960: (
        "efeb7256729b91f3cac4523020121520f3c647bb1337f8ed9381ab0e370d0370",
        "fc33e20d3a2acc57f35cdd1f8339aa9ed53e0572d07ddf7dab7057f13c72ee2e",
        "666d1e540b8d39dabdee44ec34903908e1e15942ddd16943dc3516a7d875ac50",
    ),
}

# The generator emits straight-line float assignments with at most one
# binary operation per RHS. Match complete statements, so neither a sign
# inside a scientific literal nor a plus in an array index is charged.
KERNEL = re.compile(r'\s*extern "C" __global__ void (\w+)\(([^(){}]+)\) \{([^{}]+)\}')
ATOM = r"(?:[abuwz]\d+|(?:a|b|cut|x|z)\[[ij]\+\d+u\])"
VALUE = rf"(?:-?{ATOM}|\(-{ATOM}\)|\(-\(-{ATOM}\)\))"
STATEMENT = re.compile(
    rf"(?:float [abuwz]\d+=|(?:out|x|y)\[[ij]\+\d+u\]([+-]?)=)"
    rf"{VALUE}(?:([+-]){VALUE}|\*\((-?\d+\.\d+e[+-]\d+)f\))?;"
)


def kernels(source, n, k):
    """Return scalar additions, subtractions and scales per thread per kernel."""
    prefix = "typedef unsigned int uint;"
    if not source.startswith(prefix):
        raise ValueError("unexpected CUDA preamble")
    position = len(prefix)
    costs = {}
    end = len(source.rstrip())
    while position < end:
        match = KERNEL.match(source, position)
        if not match:
            raise ValueError(f"unexpected CUDA syntax at byte {position}")
        name, args, body = match.groups()
        if name in costs:
            raise ValueError(f"duplicate kernel {name}")
        position = match.end()
        lines = [s.strip() for s in body.splitlines() if s.strip()]
        # Recognize just the integer indexing emitted by cuda_schedule.py.
        index = ["uint i=blockIdx.x*blockDim.x+threadIdx.x;"]
        if "uint base" in args:
            index.append("out+=base;" if name.startswith("scatter_") else "a+=base;")
        if name.startswith("adj"):
            index.append("uint j=i;")
        elif "[j+" in body:
            index.append(f"uint j=(i/{k})*{n}+i%{k};")
        if lines[:len(index)] != index or len(lines) == len(index):
            raise ValueError(f"{name}: unexpected indexing or empty kernel")

        add = sub = scales = 0
        for line in lines[len(index):]:
            statement = STATEMENT.fullmatch(line)
            if not statement:
                raise ValueError(f"{name}: unrecognized statement {line!r}")
            store, op, scale = statement.groups()
            add += (store == "+") + (op == "+")
            sub += (store == "-") + (op == "-")
            if scale is not None and abs(Decimal(scale)) != 1:
                scales += 1
        costs[name] = add, sub, scales
    return costs


def count(n, method, steps, source):
    d2 = method == "d2"
    k = n // (20 if d2 else 8)
    costs = kernels(source, n, k)
    used = set()
    # Group the scalar assignments as in the proof, separately from the
    # launch-time profiler. A full position represents k**2 scalar entries.
    expected = ({"front0":1482, "front1":1528, "map0":9827, "map1":9328,
                 "adj":10241, "finish":1705} if d2 else {"pack":930, "scatter":744})
    stages = dict.fromkeys(expected, 0)
    adds = subs = scales = products = sums = leaves = 0
    for step in steps:
        name = step["name"]
        if "gemm" in step:
            # cuda_trials.build multiplies (b,m,k) by (b,k,k) in one batch.
            b, m, width = step["gemm"]
            if name != "leaf" or b <= 0 or m != (k if d2 else k // 2) or width != k:
                raise ValueError(f"{method}: unexpected GEMM {step}")
            dots = b * m * width
            products += dots * k
            sums += dots * (k - 1)
            leaves += b
        else:
            threads = step["threads"]
            # Each HS2 pack_x and scatter runs twice, once per half-height
            # strip. The full-height pack_y runs once per group.
            full = d2 or name.startswith("pack_y_")
            if threads != (k*k if full else k*k//2) or threads % 128:
                raise ValueError(f"{method}: unexpected launch {step}")
            a, s, c = costs[name]
            stage = next((label for label in stages if name.startswith(label)), None)
            if not stage:
                raise ValueError(f"{name}: unrecognized map")
            stages[stage] += (a+s+c)*threads
            adds += a * threads
            subs += s * threads
            scales += c * threads
            used.add(name)
    if used != costs.keys():
        raise ValueError(f"{method}: unused CUDA kernels {sorted(costs.keys() - used)}")
    for label, coefficient in expected.items():
        if stages[label] != coefficient * k*k:
            raise ValueError(f"{method} {label}: unexpected stage cost at {n}")
    if scales != (1477 if d2 else 0)*k*k:
        raise ValueError(f"{method}: unexpected nonunit scale count")
    maps = adds + subs + scales
    gemm = products + sums
    rank = 3990 if d2 else 343
    if leaves != (rank if d2 else 2*rank) or gemm != rank * k*k * (2*k - 1):
        raise ValueError(f"{method}: inconsistent classical leaf cost")
    if maps != (34111 if d2 else 1674) * k*k:
        raise ValueError(f"{method}: unexpected map total {maps} at {n}")
    coefficients = {name+"_per_position": value//(k*k) for name, value in stages.items()}
    return dict(**coefficients, map_additions=adds, map_subtractions=subs, map_scales=scales,
                map_ops=maps, gemm_products=products, gemm_additions=sums,
                gemm_ops=gemm, total_ops=maps + gemm)


def row(root, n):
    data = {}
    for name, expected in zip(FILES, DIGESTS[n], strict=True):
        path = root / str(n) / name
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"{path}: SHA-256 differs from the archived export")
        data[name] = raw.decode("ascii")
    plan = json.loads(data["plan.json"])
    methods = plan["methods"]
    if set(methods) != {"d2", "hs2"} or plan["buffers"]["out"] != 4*n*n:
        raise ValueError(f"unexpected methods or order in {n}/plan.json")
    result = dict(order=n)
    for name in ("d2", "hs2"):
        counts = count(n, name, methods[name], data[name + ".cu"])
        result.update({name + "_" + key: value for key, value in counts.items()})
    if 6400*(result["hs2_total_ops"] - result["d2_total_ops"]) != n*n*(2191*n-348836):
        raise ValueError(f"Difference disagrees with the symbolic formula at {n}")
    for key in ("gemm_products", "gemm_ops", "total_ops"):
        reference = result["hs2_" + key]
        saved = reference - result["d2_" + key]
        result[key + "_saved"] = saved
        result[key + "_saved_pct"] = f"{Decimal(100) * saved / reference:.8f}"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans", type=Path, default=Path("plans"),
                        help="directory containing the four order folders (default: ./plans)")
    args = parser.parse_args()
    try:
        # Validate all four orders before emitting even the header.
        rows = [row(args.plans, n) for n in DIGESTS]
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
