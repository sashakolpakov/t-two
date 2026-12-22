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
direct cuBLAS. The Apple timing advantage did not carry over at this order. Separating the effects of layout, kernel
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

## Where the arithmetic savings go

At order 10,240, D2 performs 3,990 × 512³ scalar multiplications in
the library calls. HS2 performs 686 × 640 × 1,280². D2 therefore saves
25.55% of those multiplications. The ratio stays fixed as we scale
every block. This count excludes the linear maps.

We placed CUDA events between launches on card 1 and recorded seven
passes after warm-up, using zero-filled resident buffers to isolate
the schedule. Each cell below is the median of the corresponding
stage sum, in milliseconds. This diagnostic has its own clock
boundaries and input values. Use the Gaussian trials for end-to-end
comparisons.

| Stage | D2 | HS2 |
| --- | ---: | ---: |
| Form inputs, including D2 front | 1.95 + 25.41 | 12.62 |
| Batched products | 44.46 | 61.85 |
| Reconstruct output, including D2 finish | 14.25 + 1.66 | 7.43 |

D2 saves about 17 ms in the products and spends about 23 ms extra
in the maps. Counting one four-byte access per explicit array read
or write, including both for an accumulating store, gives 24.12 GB
for D2 and 11.15 GB for HS2 outside the products. These are logical
accesses. Cache reuse and register spills can change physical traffic.

Doubling the order multiplies the map work by four and the leaf
arithmetic by eight. Throughput can change too, especially when
the leaf side changes from 512 to 1,024. We therefore measured the
complete schedules again.

## Larger orders

The [scaling records](cuda-scaling/) use the same six permutations,
FP32 settings, full-device FP64 checks and replay protocol as above.
Each row below covers one input pair. Times are median CUDA event
milliseconds. Savings use the median of paired time fractions.

| Order | Card | Seed | D2 | HS2 | Direct cuBLAS | Saved vs HS2 | Saved vs cuBLAS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20,480 | 0 | 20261222 | 563.60 | 626.88 | 736.57 | 10.05% | 23.38% |
| 20,480 | 1 | 20261223 | 568.17 | 629.67 | 743.57 | 9.90% | 23.62% |
| 30,720 | 0 | 20261222 | 1760.49 | 2083.03 | 2560.88 | 15.41% | 31.15% |
| 30,720 | 1 | 20261226 | 1768.37 | 2102.07 | 2578.02 | 15.90% | 31.42% |
| 40,960 | 0 | 20261225 | 4014.36 | 4992.82 | 6180.99 | 19.47% | 35.05% |

D2 won all 30 larger rounds against both controls on both clocks.
Its largest relative Frobenius error was 4.91 × 10⁻⁵, compared with
1.03 × 10⁻⁵ for HS2 and 2.56 × 10⁻⁶ for direct cuBLAS.

The 10,240 result motivated this size sweep. It is exploratory.
The larger schedules use more memory and do not meet the original
2 GiB target. These tests compare fixed outer decompositions. The
best Strassen depth or strip count may change with order.

To repeat, copy `cuda_profile.py` and `cuda_scale.py` into the
export directory and run the following there with the same environment.
The scaling script distinguishes offsets in a full matrix from offsets
in packed blocks, rescales the leading dimensions and adjusts strip
origins, allocation sizes and launch counts. The larger tests ran
on separate cards with some overlap.

~~~sh
CUDA_VISIBLE_DEVICES=1 nice -n 15 python cuda_profile.py
python cuda_scale.py 20480
python cuda_scale.py 30720
(cd 20480 && CUDA_VISIBLE_DEVICES=0 nice -n 15 python cuda_trials.py 20261222 n20480-20261222.json)
(cd 20480 && CUDA_VISIBLE_DEVICES=1 nice -n 15 python cuda_trials.py 20261223 n20480-20261223.json)
(cd 30720 && CUDA_VISIBLE_DEVICES=0 nice -n 15 python cuda_trials.py 20261222 n30720-20261222.json)
~~~

Run `python3 -B check_cuda_scaling.py` in the original directory to
regenerate the scaled sources, check their hashes and summarize the
records.

## Follow-up measurements

We kept the same compiler options and 128-thread blocks for the
end-to-end tests. To check that choice we screened 32, 64, 128 and
256 threads with and without NVRTC's `--restrict` option at 10,240
on card 1. The [screen](cuda-scaling/screen.json) runs only the maps
on zero-filled buffers, skipping the products. Each choice gets two
warmups and seven samples. The lowest median for each schedule came
at 256 threads without the flag. D2 moved from 43.09 to 42.75 ms
and HS2 from 20.01 to 19.79 ms. These small changes give little
reason to expect a wider gap from launch size alone.

We repeated 30,720 on card 1 with a fresh seed and extended the
range to 40,960 on card 0. At 40,960 the common pool alone occupies
about 31 GiB. The FP64 reference takes another 12.5 GiB, so the
runner computes 4,096 × 8,192 tiles on the card and stores them on
the host. It then checks every output in 1,024-row panels, accumulating
squared Frobenius norms. These transfers and checks are outside
the timed intervals. The two cards shared a host during these runs.

Copy `cuda_tune.py` and `cuda_large.py` into the export directory in
addition to the files used above. Use the same environment as before.

~~~sh
CUDA_VISIBLE_DEVICES=1 nice -n 15 python cuda_tune.py
(cd 30720 && CUDA_VISIBLE_DEVICES=1 nice -n 15 python cuda_trials.py 20261226 n30720-20261226.json)
python cuda_large.py
(cd 40960 && CUDA_VISIBLE_DEVICES=0 nice -n 15 python cuda_trials.py 20261225 n40960-20261225.json)
~~~
