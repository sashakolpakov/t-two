# One signed level on the Apple M5

A dense square of side `4L` and the permuted cycle of 64 products of side
`L` use exactly the same number of scalar multiplications under either
algorithm. They need different additions and memory access patterns.
For example, dense 4,096 and the 1,024-wide cycle each use 68,719,476,736
direct scalar products or 60,129,542,144 signed products. The signed
method saved 4.43% of GPU time on the dense square and lost 15.71% on
the cycle. Both comparisons were unanimous over 16 rounds.

At twice those widths, the signed method with sharing saved 19.50% on
the dense square and 7.37% on the cycle. For the cycle it also saved
4.72% of wall time. The independent version saved 7.01% on the GPU in
its separate comparison with direct but took 2.50% longer by wall clock.

## Programs and accounting

* **Direct** reads the input blocks and writes the output without a pack.
* **Shared** forms the seven Strassen operands once per active input block,
  sums products before recovery, and decodes each output block once.
  On one dense block this is ordinary one-level Strassen.
* **Independent** forms the same seven operands for each path, decodes
  each path separately and adds decoded outputs at repeated destinations.

Every method issues one MPS matrix multiplication per path on one command
buffer. The signed methods use the same path order and a batch of seven
half-width products per path. Direct uses a single full-width product per
path. The [schedule generator](plans.py) adds matrix views with checked byte
offsets and an accumulation flag to the existing native replay driver.

For the cycle the inputs each have two present blocks per row, the output
has three, and all three arrays store blocks in sorted order. The 16 rows,
inner indices and columns have independently permuted labels. All methods
follow the same 48 initial paths and 16 further contributions. For side
`L = 2k`, counts of participating left, right and output blocks `a,b,D`, and
`T` paths, the scalar bills are

~~~text
direct       (2 T L − D) L²
shared       (14 T k + 5(a+b) + D) k²
independent  (14 T k + 15 T − 4D) k²
~~~

These count real additions and multiplications, with signs and copies
free. They describe the algorithms, independent of internal MPS operations.
Sharing removes 400 k² additions on the cycle. At width 1,024 that is
0.087% of independent arithmetic. The signed workspace falls from 1,344
to 784 MiB. The direct program uses no additional matrix arrays. The
benchmark allocates the larger workspace of each pair for the whole
session. Input and output storage, index tables, FP64 validation and
library objects are additional to each workspace entry.

## Measurement

Each row is a separate two-method comparison with seeds 20261222 and
20261223. We draw all left blocks and then all right blocks from each
NumPy FP32 normal stream. Each seed has two warm-ups per method and
four pairs of reversed rounds. GPU timestamps include all numerical
work, including packing, adding repeated destinations and recovery.
The wall clock includes encoding, submission and synchronization.
Setup, compilation, transfers and verification are outside the clocks.
Metal fast math and MPS reduced precision were disabled. The runner
checks full SHA-256 equality of both warm-ups and a final replay from
NaN-filled output. The host checks every replay entry against FP64
products and sums over the active paths, with a 3 × 10⁻⁵ relative
Frobenius limit. The largest observed relative error was 2.293 × 10⁻⁶.

GPU savings are medians of within-round fractions, so a ratio of the
reported time medians can disagree, particularly at dense width 1,024.
Different pairings have their own timing samples. The same two inputs
limit what the round counts tell us about other matrices.

## Recorded pairs

GPU times are individual medians in milliseconds. The first five rows
are dense squares. The remaining rows use the cycle. Positive savings
favor the candidate named first.

| Order | Width | Candidate vs control | Control ms | Candidate ms | GPU saved | GPU wins | Wall saved |
|---:|---:|---|---:|---:|---:|---:|---:|
| 512 | 512 | shared vs direct | 0.364 | 0.397 | -8.85% | 0/16 | -7.27% |
| 1,024 | 1,024 | shared vs direct | 2.721 | 2.630 | -2.85% | 6/16 | -2.62% |
| 2,048 | 2,048 | shared vs direct | 4.691 | 5.251 | -9.20% | 0/16 | -8.75% |
| 4,096 | 4,096 | shared vs direct | 40.479 | 39.042 | +4.43% | 16/16 | +4.36% |
| 8,192 | 8,192 | shared vs direct | 462.562 | 354.770 | +19.50% | 16/16 | +19.48% |
| 8,192 | 512 | independent vs direct | 6.306 | 9.930 | -59.02% | 0/16 | -44.32% |
| 8,192 | 512 | shared vs direct | 7.052 | 9.029 | -32.61% | 0/16 | -27.50% |
| 8,192 | 512 | shared vs independent | 9.740 | 7.576 | +17.39% | 16/16 | +15.61% |
| 16,384 | 1,024 | independent vs direct | 38.212 | 52.273 | -35.84% | 0/16 | -34.29% |
| 16,384 | 1,024 | shared vs direct | 38.178 | 44.451 | -15.71% | 0/16 | -15.77% |
| 16,384 | 1,024 | shared vs independent | 51.485 | 44.384 | +13.88% | 16/16 | +12.63% |
| 32,768 | 2,048 | independent vs direct | 656.972 | 606.506 | +7.01% | 13/16 | -2.50% |
| 32,768 | 2,048 | shared vs direct | 629.449 | 567.057 | +7.37% | 15/16 | +4.72% |
| 32,768 | 2,048 | shared vs independent | 614.013 | 606.002 | +2.27% | 11/16 | +2.07% |

[Main raw samples](m5.json) · [Main counts, timings and errors](summary.csv)
· [Larger cycle raw samples](m5-wide.json) · [Larger cycle summary](summary-wide.csv)

## Reproduce

The standard-library checks regenerate plans, count operations from their
GEMM shapes, check paired orders and replay hashes, and verify both CSV
files. The optional CUDA schedule comparison requires no GPU. Add
`--inputs` with NumPy 2.4.4 to regenerate the Gaussian streams on macOS.

~~~sh
python3 -B -S audit.py --cuda-schedule
python3 -B -S audit.py --report m5-wide.json --cuda-schedule
~~~

For fresh timings on an M5, install NumPy and the macOS command-line
developer tools. Use fresh filenames. The largest main Metal buffer pool
is 2,112 MiB. The additional width-2,048 cycle uses up to 7 GiB, checked
on a 24 GiB system with normal memory pressure.

~~~sh
python3 -B measure.py --output fresh.json
python3 -B wide.py --output fresh-wide.json
python3 -B audit.py --report fresh.json --inputs --write fresh.csv
python3 -B audit.py --report fresh-wide.json --inputs --write fresh-wide.csv
~~~
