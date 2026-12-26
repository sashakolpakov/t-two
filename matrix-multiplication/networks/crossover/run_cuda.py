"""Use the original paired comparison unchanged, adding only the permitted order/VRAM entry.

Run in a fresh directory containing the frozen 10240 export and cuda_scale.py.
Put matrix-multiplication/networks on PYTHONPATH first. Each invocation runs one order.

CUDA_VISIBLE_DEVICES=1 nice -n 15 python3 -B run_cuda.py 15360
CUDA_VISIBLE_DEVICES=1 nice -n 15 python3 -B run_cuda.py 12800
CUDA_VISIBLE_DEVICES=1 nice -n 15 python3 -B run_cuda.py 17920
"""
import argparse
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

ORDERS = (12800, 15360, 17920)
LIMIT = 24


def run(n):
    import cuda_scale
    import d2_pairs_cuda as original
    plan = Path(str(n)).resolve()
    output = Path(f"d2-pairs-{n}-a6000.json").resolve()
    if plan.exists() or output.exists():
        raise FileExistsError("Choose an unused order in a fresh export directory")
    cuda_scale.scale(n)
    with patch.dict(original.LIMITS, {n: LIMIT}), patch.object(
            original.sm, "TOLERANCE", original.TOLERANCE), chdir(plan):
        original.run(plan, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("order", type=int, choices=ORDERS)
    if not __debug__:
        parser.error("enable assertions")
    run(parser.parse_args().order)
