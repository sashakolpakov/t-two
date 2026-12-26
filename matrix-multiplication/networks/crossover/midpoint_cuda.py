"""Independent rescaling from the 10240 export to the exploratory 11520 midpoint.

Use the same original plan folder and PYTHONPATH as run_cuda.py.
    CUDA_VISIBLE_DEVICES=1 nice -n 15 python3 -B midpoint_cuda.py

This exporter also runs offline at all three coarser orders to compare its
bytes to cuda_scale.py. check_cuda.py checks the midpoint's block addresses,
launch schedule, operation counts, source digests and paired measurements.
"""
from contextlib import chdir
import json
from pathlib import Path
import re
from unittest.mock import patch

from run_cuda import LIMIT

N = 11520
BASE = 10240


def scale(n, destination):
    """Keep the number and shape of the coarse blocks fixed."""
    if n not in (N, 12800, 15360, 17920):
        raise ValueError(n)
    destination.mkdir()

    def scaled(value, power):
        result, rem = divmod(value * n**power, BASE**power)
        if rem:
            raise ArithmeticError("A scaled dimension is fractional")
        return result

    plan = json.loads(Path("plan.json").read_bytes())
    for buf, size in plan["buffers"].items():
        plan["buffers"][buf] = scaled(size, 2)
    for name, steps in plan["methods"].items():
        k = BASE // (20 if name == "d2" else 8)
        width = scaled(k, 1)
        for step in steps:
            if "gemm" in step:
                batch, rows, side = step["gemm"]
                step["gemm"] = [batch, scaled(rows, 1), scaled(side, 1)]
            else:
                step["threads"] = scaled(step["threads"], 2)
                assert step["threads"] % 128 == 0
                if "params" in step:
                    step["params"] = [scaled(x, 2) for x in step["params"]]

        def address(m):
            offset = int(m[2])
            if m[1] == "j" and strided:
                row, col = divmod(offset, BASE)
                pos = scaled(row, 1) * n + scaled(col, 1)
            else:
                pos = scaled(offset, 2)
            assert pos < 2**32
            return f"[{m[1]}+{pos}u]"

        lines = []
        for line in Path(name + ".cu").read_text().splitlines(keepends=True):
            if line.startswith('extern "C"'):
                strided = False
            if "uint j=(i/" in line:
                strided = True
                line = line.replace(f"(i/{k})*{BASE}+i%{k}", f"(i/{width})*{n}+i%{width}")
            lines.append(re.sub(r"\[([ij])\+(\d+)u\]", address, line))
        (destination / (name + ".cu")).write_text("".join(lines))
    (destination / "plan.json").write_text(json.dumps(plan, sort_keys=True))
    runner = Path("cuda_trials.py").read_text().replace("n=10240", f"n={n}")
    (destination / "cuda_trials.py").write_text(runner)


if __name__ == "__main__":
    import d2_pairs_cuda as original
    if not __debug__:
        raise RuntimeError("Enable assertions")
    folder = Path(str(N)).resolve()
    output = Path(f"d2-pairs-{N}-a6000.json").resolve()
    if output.exists():
        raise FileExistsError(output)
    scale(N, folder)
    with patch.dict(original.LIMITS, {N: LIMIT}), patch.object(
            original.sm, "TOLERANCE", original.TOLERANCE), chdir(folder):
        original.run(folder, output)
