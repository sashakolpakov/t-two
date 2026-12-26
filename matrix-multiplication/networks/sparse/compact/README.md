# Six batched calls on the permuted block cycle

**At stored block width 2,048 the signed product saved 4.74% against the fastest
tested direct method that accepts and returns the original layout.** It saved
10.61% against the [original sparse control](../bsr_cuda.py). At width 1,024
the original control was faster. The cycle has 16 block indices, so the two
full matrix orders are 32,768 and 16,384.

Each row compares one signed program with one control in an independent
16-round session. Times are median CUDA event milliseconds. Savings are
the median of the paired values `100 × (1 − signed/direct)`. All rows use
the one-level signed program with a transposed left operand (`c11`).

| Width | Direct method | Direct ms | Signed ms | GPU saved | GPU wins | Wall saved |
|---:|---|---:|---:|---:|---:|---:|
| 1,024 | [Original pointer batches](cyclic.json) | 6.744 | 7.541 | −12.22% | 0 | −12.13% |
| 1,024 | [Six calls, including transpose and permutations](controls-small.json) | 7.428 | 7.250 | +2.28% | 14 | +2.30% |
| 2,048 | [Original pointer batches](cyclic.json) | 52.801 | 47.437 | +10.61% | 16 | +10.60% |
| 2,048 | [Six calls, including permutations](controls.json) | 50.207 | 46.804 | +6.76% | 16 | +6.68% |
| 2,048 | [Six calls, including transpose and permutations](controls.json) | 49.274 | 46.926 | +4.74% | 16 | +4.54% |

**Layout matters.** In the last row the signed program saved 4.77% and 4.66% on the individual
seeds. As a sensitivity
test, we handed the direct method its inputs already in cyclic order and
accepted its output in cyclic order. With the left transpose also free,
direct took 43.237 ms against 47.132 ms for the full signed call. Direct won
all 16 rounds. The [records](controls.json) label these asymmetric controls
`free0` and `free1`, with the last digit indicating the left transpose.

## Implementation

Write each input as two lists, one on the diagonal and one shifted by a
single block along the unpermuted cycle. The output has three such lists.
For vertex `i`, with indices modulo 16, the four paths give

```text
C0[i] = A0[i] B0[i]
C1[i] = A0[i] B1[i] + A1[i] B0[i+1]
C2[i] = A1[i] B1[i+1]
```

The two shifted lists split at wraparound. [Six strided batches](cyclic.py)
cover 16, 16, 15, 1, 15 and 1 paths. The final two accumulate into the
middle output list. The signed maps read the original sorted blocks, pack
the seven forms in cyclic order, and write recovered blocks directly in
the original sorted order. A shared-memory tile can transpose the left
forms during packing. [Matched direct controls](controls.py) pay for their
layout changes in separate kernels. Both use captured CUDA graphs and
cuBLASLt algorithm 20, tile 24, stages 26, swizzle and custom option zero,
with zero library scratch. The original control uses two pointer batches
without a graph.

Signed scratch for one level is 784 MiB at width 1,024 and 3,136 MiB at
2,048. The matched direct controls use 448 and 1,792 MiB. The original
control needs no additional matrix buffers. These totals omit common
resident data, index arrays, library objects and FP64 validation.

## Evidence and reproduction

The RTX A6000 tests used CUDA runtime 12.9, cuBLAS 12.9.2, CuPy 14.3.0 and
FP32 throughout the measured calls, with TF32 disabled. Each original seed
(20261222 and 20261223) has two warm-ups, four pairs of reversed rounds,
and a replay. All methods overwrite NaN-filled outputs for checks against
a full FP64 sum over the 64 paths. At width 2,048 the maximum relative
Frobenius errors were 1.14945 × 10⁻⁶ for the one-level signed program and
8.10661 × 10⁻⁷ for direct. The test limit was 2 × 10⁻⁴. Both error statistics for the
cyclic runs matched the corresponding original signed and direct records
exactly.

The [complete table](summary.csv) includes the rectangular split at each
[inner vertex](vertex.json), [transposed packing](transpose.json), and
[one Lt call per path](tuned.json). None beat the original control at
both widths. The cyclic implementation also tests two levels (`c2`,
`c12`) and one level without transposition (`c1`). Each of those won
all 16 GPU rounds against the original control at width 2,048.

Run from this directory. The first command checks the checked-in records
using Python alone. The remaining commands require the CUDA environment
and fresh output names.

```sh
python3 -B -S audit.py
CUDA_VISIBLE_DEVICES=0 python3 -B cyclic.py fresh-cycle.json
CUDA_VISIBLE_DEVICES=0 python3 -B controls.py fresh-controls.json
CUDA_VISIBLE_DEVICES=0 python3 -B controls.py fresh-small.json --widths 1024 --controls paid0 paid1
CUDA_VISIBLE_DEVICES=0 python3 -B compare.py --output fresh-vertex.json
CUDA_VISIBLE_DEVICES=0 python3 -B transpose.py fresh-transpose.json
CUDA_VISIBLE_DEVICES=0 python3 -B tuned.py fresh-tuned.json
```
