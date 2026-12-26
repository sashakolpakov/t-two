# Can CUDA scheduling move the dense crossover?

These experiments keep the order at 10,240, the FP32 D2 scalar expressions
and the two-strip HS2 control. Each candidate runs against HS2 in a separate
two-method session. Each method starts with the original A and B. The timed call
includes the two initial transforms, all operand maps, all 3,990 order-512
products, recovery and the final output transform.

* **Pipeline** uses two nonblocking streams for preparation and recovery.
  The main stream performs the products and the initial and final transforms.
  Events protect each input and output slot from reuse until its consumer
  finishes. The low 144 MiB of the output serve as one product slot.
  All shared front-transform values lie above that slot. A second slot for
  each of the two operands and one product costs 432 MiB.
* **Grouped** dispatches adjacent thread blocks to the same 128 positions
  of neighboring operand maps to encourage cache reuse. It combines the
  original batches into three batches of 1,440, 1,360 and 1,190 products.
  The original 29 adjoints run in their original order. The shared arrays
  for HS2 remain allocated. Three additional 1,440 MiB FP32 arrays hold
  the packed operands and products.
* **Grouped with combined recovery** uses the same packed matrices and
  workspace. It replaces the 29 recovery launches with one per group.
  Each thread maintains partial results for a single position in each tile.
  It updates them in their original order and writes each updated tile once
  per group. The number of direct FP32 tile accesses in these kernels falls
  from 7,931 to 5,757. The reduction of 2,174 MiB counts logical accesses.
  Actual device traffic also depends on cache hits and register spills.

The original shared pool is 1,993.25 MiB. Device memory used in validation
and library workspaces is additional. The JSON field `pool_bytes` records
the size of CuPy's memory pool after each replay.

## Protocol

We use the two original normal inputs with seeds 20261222 and 20261223.
Each seed has one warm-up per method, four pairs of mutually reversed
rounds, then a replay. TF32 is disabled. The full FP64 validation covers
every output entry before and after timing. After the replay we compare
the candidate and the original serial D2 bit-for-bit. This comparison
and the FP64 computations are outside the timed region. The pipeline's CUDA
event and wall-clock intervals include the final stream join. GPU savings are
the median of `100 * (1 - candidate / HS2)` across matched rounds.

## Reproduce

Use the [frozen CUDA export](../../cuda-trials.md#reproduce-the-original-runs)
as the plan directory, including `cuda_trials.py`. Run from this directory
using the same Python and CuPy environment as the two-method CUDA tests.

```sh
python3 -B pipeline.py --plan /path/to/10240 --variant grouped --output grouped-new.json
python3 -B pipeline.py --plan /path/to/10240 --variant pipeline --output pipeline-new.json
python3 -B recovery.py --plan /path/to/10240 --output recovery-new.json

python3 -B pipeline.py --check grouped-hs2.json
python3 -B pipeline.py --check pipeline-hs2.json
python3 -B recovery.py --check recovery-hs2.json
```

The `--check` option verifies the input hashes and both error statistics against the archived
serial replay. For grouped dispatch it regenerates the CUDA source using
the plans in [the reproducibility package](../t-two-repro.pyz).

## Measurements

These sessions used RTX A6000 card 0, CUDA runtime 12.9, cuBLAS 12.9.2,
CuPy 14.3.0 and NumPy 2.4.4. Each pair of medians below belongs to a single
session. Positive savings favor the candidate. Each session has 16 rounds.

| Candidate | GPU ms | HS2 ms | GPU saved | Wall ms | HS2 wall ms | Wall saved | GPU wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Pipeline](pipeline-hs2.json) | 91.509 | 88.037 | −3.793% | 91.683 | 88.098 | −3.953% | 0 |
| [Grouped](grouped-hs2.json) | 91.028 | 88.207 | −3.251% | 91.125 | 88.310 | −3.118% | 0 |
| [Grouped with combined recovery](recovery-hs2.json) | 103.889 | 87.290 | −18.578% | 103.958 | 87.361 | −18.561% | 0 |

The grouped preparation came closest to HS2. Its median paired time difference
was 2.870 ms in favor of HS2. All three candidates agreed bit-for-bit with
serial D2 on both replays. The maximum relative Frobenius errors were
2.480 × 10⁻⁵ for D2 and 5.138 × 10⁻⁶ for HS2. The maximum absolute errors
were 0.07049 and 0.006305, rounded upward. In the separate
[serial trial](../repeat-hs2/cuda-dense/d2-pairs-10240-a6000.json) the
median paired gap was 5.237 ms in favor of HS2. A direct comparison of
grouped and serial D2 would require both in the same session.

Combining recovery reduced the number of direct accesses and took longer.
CUDA reported 255 registers per thread in each of the three resulting
kernels and 3,216, 1,808 and 3,536 bytes of local storage per thread,
respectively. These resource demands are consistent with register pressure.
The experiments did not measure physical memory traffic or isolate a cause.

The recorded sessions lasted 19.60 s for the pipeline, 64.23 s for grouped
preparation, and 48.24 s for grouped preparation with combined recovery.
These elapsed times include setup and validation, and the runs shared a
compiler cache. The corresponding CuPy pool sizes after replay were
4,105.25, 7,993.25 and 7,993.25 MiB. The JSON files retain raw round timings,
input hashes, environment information, program hashes and verification results.
