"""Count generated Strassen map operations and SIMD products without Metal."""
from itertools import product
import re

import cycle_control as cc


def check_binary():
    """Test the signed forms on all pairs of 2x2 matrix units."""
    def apply(rows, x):
        return [sum(x[abs(j)-1] if j > 0 else -x[-j-1] for j in row) for row in rows]

    for i, j in product(range(4), repeat=2):
        a = apply(cc.LEFT, [int(k == i) for k in range(4)])
        b = apply(cc.RIGHT, [int(k == j) for k in range(4)])
        z = apply(cc.OUT, [x*y for x, y in zip(a, b, strict=True)])
        assert z == [int(i % 2 == j//2 and k == 2*(i//2)+j % 2) for k in range(4)]


def kernel_cost(kernel):
    """Scalar additions per thread and 8x8 products per SIMD group.

    Read the generated straight-line float expressions. Discard memory
    addresses so index arithmetic does not count as a matrix operation.
    """
    width = int(re.search(r"device const float([24])", kernel)[1])
    additions = calls = 0
    for line in kernel.splitlines():
        if not line.strip().startswith(("float", "dst[", "z[")):
            continue
        rhs = line.split("=", 1)[1].removesuffix(";")
        if re.fullmatch(r"(?:src|a|b)\[[^]]+\]", rhs):
            continue
        pair = re.fullmatch(r"dot8\(([^,]+),([^,]+),lane\)", rhs)
        calls += int(pair is not None)
        for expr in pair.groups() if pair else (rhs,):
            assert re.fullmatch(r"\w+(?:[+-]\w+)*", expr), expr
            additions += width*(expr.count("+") + expr.count("-"))
    return additions, calls


def verify(n):
    """Check dispatched counts against the full 18-add recursion to side 8."""
    if not __debug__:
        raise RuntimeError("enable assertions")
    check_binary()
    source, stages, _ = cc.build(n)
    costs = {name: kernel_cost(body) for name, body in re.findall(
        r"kernel void (std_(?:map_\d+_\d|leaf))\((.*?)\n}", source, re.S)}
    linear = leaves = 0
    for stage in stages:
        name, threads = stage["name"], stage["threads"]
        assert threads % 32 == 0
        if name == "std_split":
            # Each input selects a copy (0), a sum (1) or a difference (2).
            modes = stage["params"][3::3]
            assert len(modes) == 2 and set(modes) <= {0, 1, 2}
            linear += 4*threads*sum(mode != 0 for mode in modes)
        elif name == "std_add":
            # Output modes 0 and 1 skip or initialize. Only 2 and 3 accumulate.
            modes = stage["params"][2::2]
            assert len(modes) == 2 and set(modes) <= {0, 1, 2, 3}
            linear += 4*threads*sum(mode >= 2 for mode in modes)
        else:
            adds, calls = costs[name]
            linear += threads*adds
            leaves += (threads//32)*calls

    expected, nodes, side = 0, 1, n
    while side > 8:
        side //= 2
        expected += nodes*18*side**2
        nodes *= 7
    assert (linear, leaves) == (expected, nodes), (n, linear, leaves, expected, nodes)
    return dict(leaves=leaves, linear=linear, products=leaves*8**3,
                total=linear+leaves*8**2*15)


if __name__ == "__main__":
    for order in (128, 256, 512, 1024, 2048, 4096, 8192):
        print(order, verify(order))
