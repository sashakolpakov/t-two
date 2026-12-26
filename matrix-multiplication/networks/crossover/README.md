# Where D2 first beats two-strip Strassen on the sampled CUDA grid

D2 lost every round at 11,520 and won every round at 12,800.
The latter was the smallest order tested here at which D2 beat HS2.
On these measurements the advantage varied with order. It dropped
at 15,360, then rose again at 17,920. These samples locate a change
in the winning method without establishing a unique threshold.

| Order | D2 leaf side | D2 GPU ms | HS2 GPU ms | GPU saved | Wall saved | D2 wins | D2 error × 10⁶ | HS2 error × 10⁶ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [10,240](d2-pairs-10240-a6000.json) | 512 | 93.88 | 88.27 | −5.56% | −5.56% | 0/16 | 24.80 | 5.14 |
| [11,520](d2-pairs-11520-a6000.json) | 576 | 140.15 | 132.43 | −5.53% | −5.51% | 0/16 | 26.28 | 5.45 |
| [12,800](d2-pairs-12800-a6000.json) | 640 | 164.74 | 185.94 | 11.64% | 11.82% | 16/16 | 27.63 | 5.74 |
| [15,360](d2-pairs-15360-a6000.json) | 768 | 264.89 | 288.53 | 8.22% | 8.21% | 16/16 | 30.23 | 6.29 |
| [17,920](d2-pairs-17920-a6000.json) | 896 | 399.74 | 450.22 | 11.48% | 11.48% | 16/16 | 32.63 | 6.79 |

The two clocks agreed on the winner in each round. The error columns
show maximum relative Frobenius errors across the two input pairs. D2
gave larger errors at every size. This experiment measures the two
fixed algorithms, with no tuning of Strassen depth, strip count or
library kernels. There is no direct cuBLAS control in these rounds.

## What each round measures

We compared two fixed schedules on one NVIDIA RTX A6000 (card 1).
D2 uses 3,990 square products of side $n/20$. HS2 uses 686 rectangular
products with dimensions $(n/16,n/8,n/8)$ in row, inner, column order.
We used CuPy 14.3.0 and NumPy 2.4.4 with TF32 disabled. CUDA events
bracket the full operation on resident FP32 arrays, including input maps,
batched multiplication and output recovery. Wall time includes host
submission and synchronization. Both clocks exclude plan construction,
compilation, input generation, transfers and validation.

For each order we regenerated two centered Gaussian input pairs with
seeds 20261222 and 20261223. Reusing the seeds across different sizes
reuses a random stream. Each method wrote a NaN-filled output once before
timing. We checked the entire product against an FP64 reference computed
on the GPU in 1,024-row panels, requiring relative Frobenius error below
$2\times10^{-4}$. A separate replay after timing had to match both this
error and the maximum absolute error.

Each input pair gave eight timed rounds. We reversed the method order
within four consecutive two-round groups. Milliseconds are medians over
the 16 calls of each method. Savings are medians of $100(1-t_{D2}/t_{HS2})$
computed within rounds. Repeated timings of a fixed pair measure timing
variation. Only two input pairs were tested per order.

## How the intermediate plans were checked

We ran 15,360, 12,800 and 17,920 in that order, then repeated 10,240
on the same card. We added 11,520 after observing the win at 12,800.
That midpoint is exploratory. All runs used the [original paired runner](../d2_pairs_cuda.py)
and the same eight method orders per seed as the earlier 10,240
confirmation. Some tests shared the host with separate work on card 0.

[run_cuda.py](run_cuda.py) uses the existing [scale exporter](../../cuda_scale.py)
and adds a 24 GiB CuPy pool limit for each intermediate order. The
10,240 run uses its original 9 GiB cap. Both guards require 3 GiB more
free device memory at entry. The cap covers the CuPy pool, including
validation buffers. It does not measure peak GPU memory.

The original exporter accepts multiples of 2,560. For 11,520 we used
[midpoint_cuda.py](midpoint_cuda.py), a separate exporter. It scales row
and column offsets of strided matrices independently, packed offsets and
thread counts by the area ratio, and leaf dimensions by the side ratio.
The [checker](check_cuda.py) requires both exporters to produce identical
bytes at 12,800, 15,360 and 17,920. At every order it compares generated
code in block coordinates to the original at 10,240, including signs,
coefficients, addresses, buffer bindings, strip origins and batch sizes.
The [arithmetic counter](../repro/counts.py) checks each launch and
counts both linear maps and classical leaf dot products. With additions,
subtractions and nonunit products charged one unit each, the HS2 cost
minus the D2 cost is $n^2(2191n-348836)/6400$.

## Reproduce

Run the following in this directory with Python 3.11 or newer and NumPy
installed. The first command regenerates the plans and checks all saved
records offline. The second writes a fresh directory for a hardware run.

~~~sh
python3 -B check_cuda.py
python3 -B check_cuda.py --export fresh
~~~

On the CUDA machine use the same checkout and the exported directory
under this directory. Use an idle card with at least 27 GiB free.

~~~sh
export CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$(cd .. && pwd)"
(
  cd fresh
  for n in 15360 12800 17920; do
    nice -n 15 python3 -B run_cuda.py "$n"
  done
  nice -n 15 python3 -B "$PYTHONPATH/d2_pairs_cuda.py" \
    --plan "$PWD" --output d2-pairs-10240-a6000.json
  nice -n 15 python3 -B midpoint_cuda.py
)
python3 -B check_cuda.py --check fresh
~~~

Use `--plans-only` to check the arithmetic and scaled schedules alone,
or `--orders 11520 12800` to check specific orders. Only hardware runs
recompute the floating-point results.
