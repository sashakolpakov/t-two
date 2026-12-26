# FP32 library kernel choice at order 10,240

This experiment changes how cuBLAS runs the leaf products in the
[original dense comparison](../crossover/README.md). Both schedules use
the same explicit cuBLASLt setting, with TF32 disabled, FP32 inputs,
accumulation and output, and zero extra library workspace.

**HS2 won all 16 complete pairs** under this kernel setting. The
[paired runner](paired.py) changed only the batched GEMM calls of the two
frozen schedules. The original row-major layouts, batch boundaries, input
maps and output recovery all remained in place. Consequently this run uses
the unpadded NN layout. Pretransposed inputs are evaluated only in the
separate search below.

| Clock | D2 median ms | HS2 median ms | Median paired saving for D2 | D2 wins |
| --- | ---: | ---: | ---: | ---: |
| CUDA events | 86.422 | 79.804 | −7.87% | 0/16 |
| Synchronized wall | 86.476 | 80.078 | −7.82% | 0/16 |

The [full record](paired.json) covers Gaussian seeds 20261222 and
20261223 with eight balanced rounds each. Savings are medians of
100 × (1 − D2 time / HS2 time) computed within each round. Both clocks
cover the complete product on resident arrays. Plan creation, library
selection, compilation, allocation, inputs, transfers and FP64 validation
are outside the timings. The wall clock includes submission and the
wait for completion. Before timing, a NaN-filled output was overwritten
and checked in full for each method. A separate replay reproduced
both errors. The maximum relative Frobenius errors were 2.480 × 10⁻⁵
for D2 and 5.138 × 10⁻⁶ for HS2. Both the relative and maximum absolute
errors agreed with the earlier CuPy run on both seeds.

Both methods had lower measured times than in the earlier CuPy run
(D2 93.88 ms, HS2 88.27 ms on CUDA events). The two runs happened
separately. Only the comparison of D2 to HS2 within each run was paired.
The first input pair was also used to choose the kernel configuration.

## Isolated leaf timings

An initial [screen](screen.json) on the first actual batch of each shape
tested the three zero-workspace configurations returned by the library
heuristic. The [wider search](sweep.json) enumerated strided algorithms,
tile IDs, stages, CTA swizzles and custom options without split K. The
library accepted 25 settings per layout. The table uses algorithm 20,
tile 24, stages 26, CTA swizzle 0, custom option 0 throughout. The
numeric IDs are specific to the tested library and GPU.

| Formula | Batch | CuPy, contiguous (ms) | Lt, contiguous (ms) | Lt, X stored transposed (ms) |
| --- | ---: | ---: | ---: | ---: |
| D2 | 136 | 1.772 | 1.568 | 1.535 |
| D2 | 144 | 1.901 | 1.607 | 1.568 |
| D2 | 3,990 | 54.422 | 48.522 | 45.822 |
| HS2 | 49 | 5.132 | 4.529 | 4.151 |
| HS2 | 686 | 71.821 | 64.566 | 58.932 |

The D2 products are 512 × 512 times 512 × 512. The HS2 products are
640 × 1,280 times 1,280 × 1,280. Each smaller batch is the first one of
its size in the schedule. For the two largest batches we captured all
operands in execution order before timing one library call. Capturing
and combining the batches requires additional storage. Prepacking,
transpose, padding, input maps and output recovery are excluded. This
table alone cannot predict the winner for the complete operation.

We used the original centered Gaussian inputs with seed 20261222.
For each shape, the search tried contiguous rows, pretransposed X or Y,
and padding every row of X, Y and the result by 16 or 32 FP32 values.
`NN`, `TN` and `NT` label the physical storage of the mathematical
operands in X, Y order. All calls compute XY. The column-major library
sees the operands in reversed order. Padding brought no gain for
the selected D2 kernel at batch 3,990.

After a warmup we timed two randomized rounds of all configurations
for each shape and layout. The best three settings carried forward to
seven newly shuffled rounds with a contiguous CuPy control. The table
gives CUDA-event medians and uses the CuPy control from the unpadded
NN rounds. Every layout has its own control samples in the JSON. All
finalists had zero measured relative Frobenius difference from the
contiguous CuPy leaf product over the entire batch. The timings describe
a search on one input pair. The fastest observed D2 batch of 3,990 took
45.580 ms (transposed X, tile 23) in the final rounds.

## Reproduction

Run `python3 -B audit.py` here to check the saved source and input hashes,
recompute the shortlist and medians, and check paired orders, timings
and validation records. The offline check needs only Python 3.11 or newer.

For live runs use a checkout with NumPy, CuPy and CUDA. The recorded
measurements used RTX A6000 card 1, CUDA 12.9, cuBLAS 12.9.2, CuPy
14.3.0 and NumPy 2.4.4. The Python wrappers rely on the CUDA 12
cuBLASLt ABI. Choose an idle card with at least 39 GiB free for
the full sweep. The paired test uses the original 9 GiB CuPy cap.

~~~sh
mkdir fresh
python3 -B ../../cuda_schedule.py fresh/plan
cp ../../cuda_trials.py fresh/plan/
export CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B screen.py --plan fresh/plan --output fresh/screen.json
python3 -B sweep.py --plan fresh/plan --output fresh/sweep.json
python3 -B paired.py --plan fresh/plan --output fresh/paired.json
python3 -B audit.py --folder fresh
~~~

The search can select different finalists on replay. The complete
comparison always uses the fixed setting above.
