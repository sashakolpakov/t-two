# When does D2 save time on an RTX A6000?

The [dedicated two-method tests](#dedicated-two-method-cuda-comparisons)
compare each candidate with its own Strassen control. At order 20,480
the original D2 schedule saved 9.83% and the fused change of means
saved 6.62%. Both won all 16 rounds against two-strip Strassen. Only
the fused candidate kept the relative error below 3 × 10⁻⁵ on both
of these centered Gaussian inputs.

The original three-method sweep found a loss for D2 at order 10,240.
D2 beat both two-strip Strassen and direct cuBLAS in every paired
round at 20,480, 30,720 and 40,960. At the largest size,
the median within-round saving was 0.972 seconds against Strassen and
2.167 seconds against cuBLAS. This comparison uses three fixed programs
on resident FP32 data. A larger error and extra working memory accompany
the time savings.

[Inspect both timing clocks](networks/cuda-crossover.html) ·
[Choose an error limit in the separate accuracy study](networks/cuda-accuracy.html)

## Original 10,240 comparison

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
direct cuBLAS. At this order the Apple timing advantage disappeared.
Separating the effects of layout, kernel implementation and device
would require further experiments.

### Protocol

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

### Reproduce the original runs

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

## Counting the timed schedules

The [standalone package](networks/repro/README.md) regenerates the
counts with `python3 -B -S t-two-repro.pyz verify --output tables`.
Its [counter](networks/repro/counts.py) checks the archived source and
plan digests, then counts each executed map expression at every launch.
One binary addition, subtraction or multiplication costs one operation.
A fused multiply-add costs two. Unary signs and copies are free.

Write m = n/20 and h = n/8. A length-k classical dot product costs
2k − 1. D2 makes 3,990 square products of side m. For each position
its front transforms, operand maps, adjoints and finish cost 3,010,
19,155, 10,241 and 1,705 operations. HS2 makes 686 products of height
h/2 and width and inner dimension h. The strips share the packed
right operand. Packing and assembly cost 930 and 744 operations per
full-block position.

* D2 costs [3,990(2m − 1) + 34,111]m².
* HS2 costs [343(2h − 1) + 1,674]h².
* Their difference, HS2 minus D2, is n²(2,191n − 348,836)/6,400.

| Order | D2 operations | HS2 operations | Arithmetic saved | GPU saved vs HS2, original sweep on card 0 |
| ---: | ---: | ---: | ---: | ---: |
| 10,240 | 1,078,953,508,864 | 1,440,826,982,400 | 25.12% | −5.78% |
| 20,480 | 8,600,043,913,216 | 11,517,893,017,600 | 25.33% | 10.05% |
| 30,720 | 28,989,616,029,696 | 38,863,075,737,600 | 25.41% | 15.41% |
| 40,960 | 68,674,014,674,944 | 92,108,252,774,400 | 25.44% | 19.47% |

The sign of the arithmetic difference is positive at compatible orders
from 160. The original sweep skipped the interval between 10,240 and
20,480. The [intermediate paired runs](networks/crossover/README.md)
recorded a 5.53% loss at 11,520 and an 11.64% saving at 12,800 on
card 1, with the same winner in all 16 rounds per size. At 12,800
D2 took 164.74 ms against 185.94 ms for HS2. The maximum relative
Frobenius errors were 2.76 × 10⁻⁵ and 5.74 × 10⁻⁶ respectively.
The sampled points locate a change in winner. They do not establish
a unique crossover. In [three scheduling trials](networks/grouped/README.md)
at 10,240 on card 0, grouping D2 inputs came closest, losing 3.25%
with 4,320 MiB of extra storage. All three schedules reproduced the
original D2 output bit for bit.
Both circuits have fixed depths. The separate 24.73% theorem uses weighted grids against a class
of recursive Strassen trees.

## Reducing the execution cost at fixed sizes

The [new D2 schedule](networks/locality/README.md) interleaves input maps and runs the original adjoints as their products finish. At order 10,240 this gave 79.81 ms against 93.67 ms for serial D2, with identical outputs. A separate trial against original HS2 gave a 9.94% saving. With the [explicit FP32 kernel](networks/leaf_tune/README.md) also applied to HS2, the programs tied at eight wins each. At order 5,120 D2 saved 15.21% over its earlier schedule but still lost to original HS2. These runs permit more working memory than the original program.

## Where the arithmetic savings go

A [new Gaussian-input repeat](networks/repeat-hs2/README.md) checked
the effect of startup and measured the stages on the same two input
pairs at each order. At 10,240 the run with six untimed products
per method still gave D2 a 5.91% penalty. The paired median saving
inside the batched products was 17.87 ms, against 23.35 ms of extra
work preparing the inputs and reconstructing the output. At 20,480
the multiplication saving reached 151.64 ms against 89.88 ms of extra
map time. The uninstrumented two-method repeat gave −5.99% and
+9.85% savings at those two orders. The original
zero-input diagnostic follows.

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
in the maps. [Counting](networks/cuda_map_traffic.py) one four-byte access per explicit array read
or write, including both for an accumulating store, gives 24.12 GB
for D2 and 11.36 GB for HS2 outside the products. The HS2 total
includes 5,603,328,000 bytes read and 5,754,060,800 bytes written.
This corrects 11.15 GB in the earlier account, which omitted the reads
of 32 subtracting updates in each strip. These are logical accesses. Cache reuse and register spills can change physical traffic.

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
2 GiB target. The best Strassen depth or strip count may change with order.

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

## Launch settings and validation at 40,960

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

## Repeating the comparison with a fresh seed

We kept all four exported files identical at each order, including the
Python runner that performs the warm-up, validation and timing. On card 0 we
ran [three new comparisons](networks/cuda-replay/) with seed 20261227,
one pair per order, in separate processes. The input hashes differ
from the original trials. Reusing one seed at different sizes reuses a
random stream. The six permutations at each order are repeated calls
on a single pair. We keep them separate from the original sweep.

The table gives median GPU milliseconds and median paired savings for D2.
For each round the saving against a control is
`100 × (1 − D2 time / control time)`. A negative value means D2 lost.

| Order | D2 | HS2 | cuBLAS | Saved vs HS2 | Saved vs cuBLAS |
| ---: | ---: | ---: | ---: | ---: | ---: |
| [10,240](networks/cuda-replay/n10240-20261227.json) | 93.63 | 87.43 | 89.27 | −7.02% | −4.39% |
| [20,480](networks/cuda-replay/n20480-20261227.json) | 564.71 | 626.75 | 735.56 | 9.81% | 23.29% |
| [40,960](networks/cuda-replay/n40960-20261227.json) | 4009.48 | 4974.01 | 6158.72 | 19.32% | 34.88% |

At 10,240 both controls beat D2 in every round. D2 won every round
against both at the two larger orders. The wall clock gave the same
ranking throughout, including savings of 19.31% and 34.88% at 40,960.

At 20,480 the D2 schedule returned the product in about 565 ms.
It saved at least 59.82 ms against HS2 and 167.37 ms against cuBLAS
in each of six rounds. Relative errors were 3.49 × 10⁻⁵ for D2,
7.26 × 10⁻⁶ for HS2 and 1.81 × 10⁻⁶ for cuBLAS. The shared buffer
plan at this size occupies 7.79 GiB, including 4.69 GiB for the two
inputs and the answer. Validation and library workspace require more.

At 40,960 the median paired GPU savings were 0.961 seconds against
Strassen and 2.149 seconds against direct cuBLAS. The new relative
errors were 4.92 × 10⁻⁵, 1.03 × 10⁻⁵ and 2.56 × 10⁻⁶ in table order.
The repeat checks a second input pair on the original card. Both
cards on the shared host were active during parts of the measurement.

### Replay or audit

Run these commands from `matrix-multiplication/` with the same local
Python and NumPy setup as for the original checks.

~~~sh
python3 -B networks/check_cuda_replay.py
python3 -B -S networks/cuda_crossover.py --check
python3 -B networks/live_cuda.py --build cuda-replay.pyz
python3 -B cuda-replay.pyz --check-plan
~~~

The [offline checker](networks/check_cuda_replay.py) regenerates all four
schedules, verifies the runner, plan and kernel hashes against the
original and fresh records, checks for reused input hashes and recomputes
the paired summaries on both clocks. These checks use the recorded
errors. To regenerate the FP32 inputs and shuffled orders independently,
run `python3 -B networks/check_cuda_replay.py --inputs-only networks/cuda-replay`
on an x86-64 machine with NumPy 2.4.4. A different architecture can
change a last bit in the random inputs. Recomputing the FP64 comparisons
requires a hardware run.

Copy the portable `.pyz` to a CUDA host with CuPy and NumPy installed.
Use a fresh output directory. The runner refuses to overwrite receipts.
The replay used the original driver and library versions.
The 40,960 run needs about 31.14 GiB for the common plan on the GPU,
additional GPU memory for validation and library work, and 12.5 GiB
of host memory for the tiled reference alone.

~~~sh
for n in 10240 20480 40960; do
  CUDA_VISIBLE_DEVICES=0 nice -n 15 python -B cuda-replay.pyz \
    --order "$n" --seed 20261227 --output "n$n-20261227.json"
done
~~~

## Choosing a method under an error limit

[Explore timing and error](networks/cuda-accuracy.html) in the separate
[change-of-means study](networks/README.md). These five records include
two versions of a harmonic change of basis. The fused version needs two
additional FP32 matrices. Consider an illustrative relative Frobenius
error limit of 3 × 10⁻⁵, chosen after seeing the data. At order 20,480
all three unmodified D2 products exceeded this limit. The fused change
brought all three below it, with errors between 2.3238 × 10⁻⁵ and
2.3270 × 10⁻⁵. Among the four methods meeting the limit, the fused
version was fastest in all 15 rounds. It saved 6.69% against HS2 and
21.09% against direct cuBLAS. At order 30,720 the same choice was
fastest in all five rounds on a single pair. These observations depend
on the centered Gaussian inputs. They give no error bound for new data.

From `matrix-multiplication/`, check the original accuracy measurements
and the offline comparison with

~~~sh
python3 -B networks/verify.py --mode gpu
python3 -B -S networks/cuda_accuracy.py --check
~~~

## Dedicated two-method CUDA comparisons

These tests time only one candidate and its Strassen control at a time.
Each input pair has one checked warm-up per method followed by four
randomized pairs of opposite orders, for eight rounds. CUDA events time
the full maps and products. Wall times include dispatch and synchronization.
Each method must overwrite a NaN-filled output and reproduce both its
relative Frobenius and maximum absolute errors after timing. We use a
full FP64 reference. The dense order-three and fused tests require
relative error below 3 × 10⁻⁵. The original D2 tests retain the earlier
2 × 10⁻⁴ guard, so we also report actual errors for each comparison.

### Dense order three

The [dense records](networks/dense-pairs-a6000.json) use seeds 29511
and 29513 at order 3,072. Both candidates multiply blocks of side 1,024.
The one-level Strassen control makes seven products of side 1,536.
Both inputs, generated kernels and error measurements match the earlier
[four-method trials](networks/structured-a6000.json) on these cases.
One-level Strassen won all 16 rounds in each dedicated comparison.

| Candidate | GPU ms | Strassen ms | GPU time saved | Wall time saved | Max relative error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tetrahedron, 25 products | 5.216 | 3.057 | −71.54% | −71.05% | 1.16 × 10⁻⁶ |
| BILR, 23 products | 3.518 | 3.047 | −16.24% | −16.09% | 1.57 × 10⁻⁶ |

Strassen’s maximum relative error was 1.41 × 10⁻⁶ on both runs.
The tetrahedron improved this error while taking longer to finish.
The repeated Strassen measurements belong to separate comparisons.

### D2 and the fused change of means against HS2

We used seeds 20261222 and 20261223 on card 0. Each candidate ran
against HS2 in a separate session. Each row pools sixteen rounds.
The two order-20,480 sessions share the same input bytes and method
orderings, with the fused candidate replacing D2. The programs reuse
the original maps, cuBLAS calls and scratch layouts. The fused candidate
also uses two extra FP32 input buffers totaling 3.125 GiB.

| Order | Candidate | GPU ms | HS2 ms | GPU saved | Wall saved | Wins | Candidate max error | HS2 max error |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,240 | [D2](networks/d2-pairs-10240-a6000.json) | 94.02 | 88.42 | −5.82% | −5.78% | 0/16 | 2.48 × 10⁻⁵ | 5.14 × 10⁻⁶ |
| 20,480 | [D2](networks/d2-pairs-20480-a6000.json) | 567.86 | 629.71 | 9.83% | 9.83% | 16/16 | 3.49 × 10⁻⁵ | 7.26 × 10⁻⁶ |
| 20,480 | [Fused D2](networks/fused-pairs-a6000.json) | 588.05 | 631.47 | 6.62% | 6.62% | 16/16 | 2.33 × 10⁻⁵ | 7.26 × 10⁻⁶ |

At 20,480 the original D2 schedule saved a median 61.83 ms per
product against HS2. Its errors exceeded 3 × 10⁻⁵ on both input pairs.
The fused change reduced those errors by 33.33% and 33.24% respectively.
The HS2 errors and reference norms agreed exactly between sessions.

The fused schedule saved a median 41.81 ms per product against HS2.
Its paired GPU savings ranged from 6.12% to 7.26%. These are timings
against the Strassen control in the same round. The separate
[five-method accuracy study](networks/cuda-accuracy.html) measures
the direct cost of adding the change of means to D2.

### When the left factor is block tridiagonal

On card 1 we kept the dense HS2 plan and the two input seeds.
The signed circuit now works on ten-by-ten block patterns. Each
comparison still uses only two programs and eight reversed-order
rounds per input.

| Right factor | GPU saved against HS2 at 10,240 | At 20,480 | GPU wins at each order |
|---|---:|---:|---:|
| General | 57.80% | 59.58% | 16/16 |
| Upper triangular | 76.06% | 77.19% | 16/16 |
| Tridiagonal | 86.84% | 87.93% | 16/16 |

HS2 does dense work on the zeros. To measure how much the substitution
itself contributes, put one multiplication on each allowed path.
This second control also knows the mask. At 10,240 the median GPU
savings over it were 3.27%, 2.86% and 1.05% respectively. At 20,480
they reached 5.82%, 4.04% and 3.89%, with 48 of 48 wins on both clocks.
The path method gave smaller errors than the signed one.
[Both clocks and controls](networks/paired-products.html) ·
[Per-seed results](networks/masked-pairs.csv) ·
[CUDA records](networks/masked-pairs-cuda/) ·
[Reproduction](networks/README.md#checking-and-rerunning-the-two-method-tests)

### Check and rerun the dedicated pairs

Run these checks from `matrix-multiplication/` with NumPy installed.
They compare source and input hashes against the original tests, verify
the eight balanced rounds and check the recorded errors before and
after timing. They recalculate savings on both clocks.

~~~sh
python3 -B networks/dense_pairs_cuda.py --check
python3 -B networks/d2_pairs_cuda.py --check
python3 -B networks/fused_pairs_cuda.py --check
~~~

For new runs use the same CUDA environment as above and a copy of the
checkout on the CUDA machine. Extract the portable archive into a fresh
directory. The two larger programs look for 27 GiB free at order 20,480.

~~~sh
python3 -B -m zipfile -e cuda-replay.pyz plans
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nice -n 15 python3 -B networks/dense_pairs_cuda.py --output dense-new.json
mkdir new-pairs
for n in 10240 20480; do
  nice -n 15 python3 -B networks/d2_pairs_cuda.py \
    --plan "plans/$n" --output "new-pairs/d2-pairs-$n-a6000.json"
done
nice -n 15 python3 -B networks/fused_pairs_cuda.py --plan plans/20480 --output fused-new.json
python3 -B networks/dense_pairs_cuda.py --check dense-new.json
python3 -B networks/d2_pairs_cuda.py --check new-pairs
python3 -B networks/fused_pairs_cuda.py --check fused-new.json
~~~
