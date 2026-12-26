# Faster execution at fixed order

The [callable dense and sparse plans](execute.py) take FP32 CuPy arrays. The dense plan keeps the 3,990 products and all original linear expressions. At order 10,240, changing their execution cut D2 time from 93.67 to 79.81 ms. Giving both D2 and two-strip Strassen (HS2) the same explicit FP32 library kernel left a tie at that order. [Sparse implementation and controls](../sparse/compact/README.md)

## What changed

1. In the [input kernels](tiles.py), consecutive thread blocks read the same 64 positions for different maps. The 29 batches touch 517 distinct input and intermediate tiles on each side. They have 2,574 references per side before reuse. The new dispatch improves locality without changing the operations in a thread. The isolated left map fell from 12.72 to 10.51 ms. Cache hits were not measured.
2. The [library tests](../leaf_tune/README.md) select an unpadded cuBLASLt FP32 algorithm with no library scratch. The explicit choice used here has ID 20, tile 24, stages 26 and zero swizzle and custom option. The same selection can be applied to HS2. At half size it makes HS2 slower than its original library choice.
3. [Two streams](overlap.py) alternate groups of 84 products, with a final group of 42. A third waits for every group covering the next original batch before applying that batch's adjoint. The 29 updates keep their original order. The main stream waits for all of them before the final transform. Independent output buffers allow concurrent use. The two clocks include all dependencies.

## Complete products

Each row is an independent two-method experiment. Positive savings favor the new D2. Original D2 and HS2 use the archived CuPy calls. HS2 Lt uses the same explicit library setting as the candidate. We did not search all possible HS2 schedules.

| Order | Control | Control ms | D2 ms | GPU saved | GPU wins | Wall saved |
|---:|---|---:|---:|---:|---:|---:|
| 5,120 | [Original D2](half/d2-serial-5120.json) | 18.197 | 15.430 | 15.21% | 16/16 | 15.14% |
| 5,120 | [Original HS2](half/hs2-5120.json) | 14.695 | 15.452 | −5.34% | 0/16 | −5.26% |
| 5,120 | [HS2 Lt](half/hs2-lt-5120.json) | 16.218 | 15.447 | 4.62% | 16/16 | 4.46% |
| 10,240 | [Original D2](main/d2-serial-10240.json) | 93.671 | 79.815 | 14.60% | 16/16 | 14.70% |
| 10,240 | [Original HS2](main/hs2-10240.json) | 88.860 | 79.844 | 9.94% | 16/16 | 9.77% |
| 10,240 | [HS2 Lt](main/hs2-lt-10240.json) | 80.118 | 79.982 | 0.05% | 8/16 | 1.48% |

[Per-input savings, errors and workspace](summary.csv) · [Runner](fixed.py) · [Audit](audit.py)

The 10,240 trial used RTX A6000 card 1. The 5,120 trial used card 0 on the same host. The two runs could share host resources. Each product used one card. Each control ran first in four of eight rounds per Gaussian pair (seeds 20261222 and 20261223). CUDA events time the entire product on resident arrays and the wall clock also counts submission and synchronization. We report the median percentage saved within pairs. Allocation, compilation, input transfer, a checked warm-up per method, replay, full FP64 validation and separate profiling are outside these timings. TF32 is disabled. The same inputs were reused to test alternative schedules, so these are implementation measurements on two inputs per order.

The maximum absolute difference from serial D2 was zero at both orders. Maximum relative Frobenius errors at 10,240 were 2.48 × 10⁻⁵ for D2 and 5.14 × 10⁻⁶ for HS2. The dense benchmark adds three arrays of 3,990 FP32 tiles to the original pool. That is 2.92 GiB at 5,120 or 11.69 GiB at 10,240, before validation and library memory. The extra capacity buys time by avoiding reuse of the same workspace during overlapping calls.

## What the isolated tests measure

* [Input and recovery](stages.json) and an [input repeat](input.json) compare [dispatch choices](screen.py) on random arrays. Explicit shared staging and atomic recovery took 38.76 and 43.08 ms respectively. They incurred local storage and were discarded. The atomic variant changes summation order.
* The [overlap screen](overlap.json) varies the number of streams, chunk size and recovery timing. The [window test](conveyor.json) varied how many maps were prepared together. A [separate screen](small.json) tested library kernels and streams at 5,120. These use synthetic inputs and are separate from the full FP64 comparisons.
* The [interleaved native run](native.json) saved 0.78% against original HS2. [Tuned products with serial recovery](lt.json) lost 3.53% to HS2 Lt. An [earlier overlapped run](weave.json) saved 0.31% against HS2 Lt. These are separate paired trials, with different product batch sizes. Neither comparison with HS2 Lt supports a clear lead for D2.

## Use on CUDA

From this directory use Python 3.12 with CuPy 14.3, NumPy and the CUDA 12 cuBLASLt library on the tested A6000. Use the default stream and one device. Keep the contiguous arrays and their addresses fixed for the lifetime of a plan. Build and run one plan at a time. Changing values in place is supported. The sparse plan captures a graph and runs a warm-up during construction. Call the returned function only inside its context.

~~~python
import cupy as cp
from execute import dense, sparse

# A and B are square FP32 arrays of side 5,120 or 10,240.
C = cp.empty_like(A)
with dense(A, B, C) as multiply:
    multiply()

# X and Y each hold 32 dense blocks of side L, with L = 1,024 or 2,048.
# left and right list (row, column) for each stored block in array order.
Z = cp.empty((48, L, L), dtype=cp.float32)
with sparse(X, Y, Z, left, right) as (multiply, output_indices):
    multiply()
~~~

The sparse interface infers the common cycle from the coordinates. It accepts arbitrary input block order and independent permutations of the 16 row, inner and column labels. Each factor has two edges per row on one cycle, with the two cycles aligned along the inner labels. Output blocks follow sorted coordinates. Other supports raise an error. This is a specialized block-sparse kernel.

## Reproduce

Run from this directory inside the checkout. Offline checks use the standard library. The archived zipapp supplies the original plans. The following scripts are separate from that archive.

~~~sh
python3 -B -S audit.py
python3 -B -S exercise.py
python3 -B -S ../leaf_tune/audit.py
python3 -B -S ../sparse/compact/audit.py
~~~

For fresh runs choose unused paths. The main trial requires at least 27 GiB available for the shared benchmark pool and validation. The small trial requires 13 GiB. The [interface check](exercise.py) compares two changes of values per shape against FP64 and verifies 200 random permutations of the cycle offline.

~~~sh
CUDA_VISIBLE_DEVICES=1 python3 -B fixed.py --size 10240 --output new-main
CUDA_VISIBLE_DEVICES=0 python3 -B fixed.py --size 5120 --output new-half
python3 -B -S fixed.py --check new-main/*.json new-half/*.json
CUDA_VISIBLE_DEVICES=1 python3 -B exercise.py --output new-values.json
~~~

The [sparse reproduction commands](../sparse/compact/README.md) include direct methods with and without charging for their preferred layout.
