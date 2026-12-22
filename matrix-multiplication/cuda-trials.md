# Testing the outer schedules on NVIDIA

We use resident 10,240 × 10,240 FP32 matrices with the same three
Gaussian seeds as the [Apple confirmation runs](confirmation-trials/summary.csv).
Input hashes agree between the NVIDIA cards. Across platforms NumPy
2.4.4 produced different bytes. In the first 128 rows of the first
matrix for seed 20261222, one of 1,310,720 entries differed by one
FP32 rounding step. We checked that panel directly. All comparisons
of methods below are paired within a device.
D2 applies the cyclic LITA maps to 3,990 products of side 512.
HS2 computes two strips of 343 products each, multiplying 640 × 1,280
by 1,280 × 1,280. Both use CuPy batched matrix multiplication with
cuBLAS. The third method calls the library once on the full matrices.

This port changes two details that matter for speed. CUDA threads handle
individual floats in row-major arrays, and cuBLAS replaces the Metal
leaf kernels, including their final in-register Strassen split. The
comparison tests the outer maps and batching choices together. The
FP64 validation and library workspace also use extra memory.

## Results

Two-strip Strassen won all 36 rounds against D2. Times are median
CUDA event times in milliseconds. The last column reports the median
of the within-round ratios D2 / HS2 minus one.

| Card | D2 | HS2 | Direct cuBLAS | D2 overhead |
| --- | ---: | ---: | ---: | ---: |
| RTX A6000 0 | 93.810 | 88.547 | 90.407 | 5.78% |
| RTX A6000 1 | 94.016 | 89.047 | 90.790 | 5.59% |

Wall time gave corresponding overheads of 5.79% and 5.59%.
Direct cuBLAS beat D2 in 35 of 36 rounds. Maximum relative errors
were 2.48 × 10⁻⁵ for D2, 5.14 × 10⁻⁶ for HS2 and 1.81 × 10⁻⁶ for
direct cuBLAS. The Apple timing advantage did not carry over to
this implementation. Separating the effects of layout, kernel
implementation and device would require further experiments.

## Protocol

The two RTX A6000 cards ran separately on the same shared Ubuntu host
with other CPU work active. The benchmark used one BLAS thread and
low CPU priority. Each process handled one input pair on one card.
TF32 was disabled. A warm-up for each method had to overwrite a
NaN-filled output and agree with a full FP64 GPU reference within
0.0002 in relative Frobenius norm. After timing, we repeated the check
and required the same error norm.

Each of the six possible method orders occurs once per input pair.
We shuffle the six rounds. CUDA events bracket the operations on the
default stream. Wall time includes submission and synchronization.
Host delays can leave gaps even in an event interval. Input generation,
compilation, transfers to the card and accuracy checks are outside the
timed region. Each card contributes 18 paired rounds.

## Reproduce

Generate the schedules from this directory with the same Python setup
used for the Apple confirmation code. Copy the resulting directory to
the CUDA machine.

~~~sh
python3 -B check_cuda_schedule.py
python3 -B cuda_schedule.py export
cp cuda_trials.py export/
~~~

On the GPU host we used driver 580.196.07, Python 3.12, NumPy 2.4.4,
CuPy 14.3.0 for CUDA 12 and cuBLAS 12.9.2.10.

~~~sh
cd export
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for gpu in 0 1; do
  for seed in 20261222 20261223 20261224; do
    CUDA_VISIBLE_DEVICES=$gpu nice -n 15 python -u cuda_trials.py "$seed" "a6000-$gpu-$seed.json"
  done
done
~~~

Run `python3 -B check_cuda_trials.py` in the original directory to
verify the [records](cuda-trials/) against regenerated source hashes,
cross-card input hashes, round order, error bounds and timing checks.
