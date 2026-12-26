# t-two

This repository studies how tensor decompositions and cyclic translations
can reduce the work of matrix multiplication. It includes proofs, executable
checks, Metal and CUDA programs, and paired GPU measurements.

[From continuous potentials to matrix multiplication · 87 pages](manuscript/harmonic.pdf) ·
[TeX source](manuscript/harmonic.tex) ·
[Short paper · 20 pages](manuscript/labels.pdf) ·
[Technical reference · 53 pages](manuscript/balanced-products.pdf) ·
[Documentation](https://sashakolpakov.github.io/t-two/) ·
[Compare 767 results at 38 orders offline](matrix-multiplication/networks/orders/all-orders.html) ·
[Explore the 26 original two-method comparisons offline](matrix-multiplication/networks/paired-products.html) ·
[Selected weighted grids](matrix-multiplication/networks/bridge/selected-grids.pyz) ·
[Full reproduction package](matrix-multiplication/networks/t-two-repro.pyz) ·
[Reproduction guide](REPRODUCING.md)

## Confirmation on fresh inputs

On two RTX A6000s, the selected weighted grids won **36 of 36 paired rounds
against fused Strassen** at its arithmetic-minimizing depth. The grid
lost **36 of 36 against direct multiplication**. These tests measure the
effect of the construction and schedule relative to a specific tree.
For latency alone, use direct cuBLAS on these dense cases and direct
block paths on the cycle.

| Product | Order | Fused Strassen ms | Grid ms | Saved vs Strassen | Direct ms | Grid ms | Grid / direct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 16,384 | 4,716.26 | 1,844.58 | 60.88% | 360.12 | 1,843.19 | 5.12× |
| Dense | 20,480 | 7,659.33 | 3,272.81 | 57.27% | 759.46 | 3,268.38 | 4.30× |
| Cycle | 32,768 | 529.72 | 355.58 | 32.88% | 49.58 | 357.08 | 7.19× |

Each grid column belongs to its own control. Times are separate GPU
medians. Savings and ratios are medians of matched rounds. Each order
uses three new inputs and four balanced rounds per input per control.
The sparse case uses the same cycle family with new permutations.
All calls include transforms and recovery on resident FP32 data.
Plan construction, warm-up and validation are separate. For example,
the shared dense plan took 311 s before serialization. Building the
16,384 grid program on the busy host took another 368 s. The savings
above apply to repeated calls with that work already done.

[Results, numerical errors and protocol](matrix-multiplication/networks/bridge/grid/leaf10/confirmation.md) ·
[By seed](matrix-multiplication/networks/bridge/grid/leaf10/confirm-seeds.csv) ·
[All 72 rounds](matrix-multiplication/networks/bridge/grid/leaf10/confirm-rounds.csv) ·
[Verify and run locally or over SSH](REPRODUCING.md#check-the-fresh-input-experiments)

## The selected grid against fused Strassen

In the paper’s original RTX A6000 trials, the grid saved **60.64% of GPU time**
at dense order 16,384 and **57.32%** at 20,480 after
[fusing the first projection](manuscript/harmonic.pdf#page=79).
On the [16-group sparse cycle](manuscript/harmonic.pdf#page=78)
it saved **32.69%**.
Each comparison uses the Strassen depth that minimizes the counted
arithmetic. Both programs share intermediate results. The cycle has
32 occupied blocks per input, 64 admissible paths and 48 output blocks.

| Product | Order | Strassen depth | Fewer operations | Strassen ms | Grid ms | GPU time saved |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 2,048 | 8 | 23.41% | 13.29 | 30.06 | −126.26% |
| Dense | 8,192 | 10 | 27.50% | 669.72 | 1,189.26 | −77.60% |
| Dense | 10,240 | 10 | 28.35% | 1,087.86 | 1,640.64 | −50.84% |
| Dense | 12,288 | 10 | 28.97% | 1,532.08 | 2,384.96 | −55.64% |
| Dense | 14,336 | 10 | 29.44% | 2,126.24 | 3,100.37 | −45.82% |
| Dense, grouped prefixes | 16,384 | 11 | 29.33% | 4,716.14 | 1,856.57 | 60.64% |
| Dense, grouped prefixes | 20,480 | 11 | 28.36% | 7,657.03 | 3,268.07 | 57.32% |
| Sparse cycle, block side 2,048 | 32,768 | 8 | 25.97% | 529.73 | 356.62 | 32.69% |

The [original dense sweep](matrix-multiplication/networks/bridge/grid/sweep.csv),
[two new dense comparisons](matrix-multiplication/networks/bridge/grid/leaf10/prefix.csv)
and [cycle trials](matrix-multiplication/networks/bridge/grid/traffic/tiled-pairs.csv)
time resident FP32 products from input transforms through ordinary
output recovery. Setup is excluded. Times are separate medians.
Each saving is the median of eight paired percentages. The dense prefix
and tiled-cycle studies used four rounds on each of two inputs, one of
which was used for tuning. Negative values
mean the grid took longer. The sparse win held in all eight rounds.
**Direct paths were faster** on that support, taking 50.99 ms against
357.95 ms for the grid in their own comparison.

At 20,480 the original point products and first projection took
6,130.39 ms. [Fusing them and grouping shared inputs](matrix-multiplication/networks/bridge/grid/leaf10/README.md)
cut that stage to 2,330.43 ms. All output hashes matched. This schedule
has been tested at the two largest dense orders. The comparison fixes
the arithmetic-minimizing tree and makes no claim over direct cuBLAS.

A separate [SSH repeat of the sparse cycle with the packaged code](matrix-multiplication/networks/repro/runs/README.md#tiled-cycle-over-ssh)
on the same sparse inputs saved **32.75%** against fused Strassen in eight
wins. The output hashes matched the original run for every method.

### Reproduce the comparison

Run from the repository root with Python 3.11 or later. The first command
uses only the standard library. It verifies both packages and exports
the tables, including `tables/selected/prefix.csv` and `tiled-pairs.csv`.
The remaining commands run the confirmation and paper trials on a 48 GiB CUDA GPU with
NumPy and CuPy.

~~~sh
python3 -B -S matrix-multiplication/networks/t-two-repro.pyz verify --output tables
python3 -B matrix-multiplication/networks/t-two-repro.pyz cuda --suite confirm --output confirmation
python3 -B matrix-multiplication/networks/t-two-repro.pyz cuda --suite prefix --orders 20480 --output dense-fresh
python3 -B matrix-multiplication/networks/t-two-repro.pyz cuda --suite tiled --output fresh
~~~

[Local and SSH instructions](REPRODUCING.md#reproduce-the-dense-prefix-experiments) ·
[Timing records](matrix-multiplication/networks/bridge/grid/traffic/tiled-events.json) ·
[Counter measurements](matrix-multiplication/networks/bridge/grid/traffic/tiled-transfer.csv) ·
[Package checksum](matrix-multiplication/networks/t-two-repro.pyz.sha256)

## The Hexagon v3 comparison

[A Tensor–Torsor Approach to Matrix Multiplication, Hexagon v3](https://hexagonmath.org/2612.05811v3)
([submitted TeX](manuscript/labels.tex)) established two distinct results.

* The six-torsor construction saves at least **24.17% of arithmetic**
  for every integer order from 8,192 against the [specified Strassen trees](matrix-multiplication/strassen-bound.md)
  with independent stopping depths.
* On dense resident FP32 data, the order-20 cyclic LITA schedule **D2**
  saved **10.83% of GPU time** against two-strip Strassen **HS2** at
  10,240 on the M5, with **10.59%** saved on the wall clock.
  D2 needed 1,975 MiB. The shared test pool took
  1,993.25 MiB. On the RTX A6000 the original D2 lost at 10,240 and won at larger
  tested sizes. At 40,960 it saved **19.47% against HS2 and 35.05%
  against direct cuBLAS** with a 31.14 GiB pool.

The [new manuscript](manuscript/harmonic.pdf) raises the uniform
arithmetic guarantee to **24.73%**. A [weighted six-coordinate circuit](matrix-multiplication/networks/weighted-bound.json)
can also take one Strassen split at the top. It still saves at least
21.09% when the reference pays 15 block additions per split and
16.93% when it pays 12. The original CUDA comparison uses D2 and
three Strassen levels for HS2. At 10,240, ten levels minimize the
standard arithmetic bill. D2 costs 52.92% more operations than that
tree, while the weighted grid costs 28.35% less.

## Which results test the selected circuit?

The [selection audit](matrix-multiplication/networks/bridge/README.md)
checks the actual forms, products, weights, recursion and control for
each claim. At 10,240 on the A6000 the [selected dense grid](matrix-multiplication/networks/bridge/grid/selected-10240.csv)
took **1,573.46 ms against 2,092.11 ms** for the ten-level signed tree,
saving **24.79% of GPU time** across eight paired wins. That tree minimizes
the arithmetic bill. HS2 took only 88.55 ms in a separate study.
The [paired sweep](matrix-multiplication/networks/bridge/grid/sweep.md) keeps both arithmetic choices fixed
within each order and gives both methods the opportunity to share data.
At 10,240 the grid saved **21.69%** against the original ten-level code
and took **50.84% longer** when the signed code fused its last split.
In the original band schedule at **16,384** it won both comparisons, saving **54.25%** against the
original depth-eleven tree and **20.20%** against the fused version.
The grid used **29.33% fewer operations** in both tests. At 20,480 it
saved 52.01% and 7.99% respectively, winning all eight rounds in each pair.
The [new pairs](matrix-multiplication/networks/bridge/grid/leaf10/prefix.csv)
keep the fused control and the same weighted grid. The updated grid
uses registers and shared memory to avoid writing the point products.
The [M5 test](matrix-multiplication/networks/bridge/grid/m5/shuffle.md) saved 39.00% by fusing the grid's
input joins at 2,048. Direct MPS still won all eight rounds.
The older D2 and one-level signed runs remain useful as controls. The ten-block runs implement the
selected outer cubes with whole-block GEMMs. The stronger masked
arithmetic bounds also require weighted inner products.

## When does the method save time?

### Faster CUDA programs at the same orders

The [new implementation](matrix-multiplication/networks/locality/README.md)
groups reads of shared inputs, runs two streams of products and recovers
the output in order. It saves **15.21% at 5,120** and **14.60% at 10,240**
against original D2. At 10,240 it saves 9.94% against original two-strip
Strassen. With the same FP32 library kernel, Strassen and D2 split the
16 rounds. At 5,120 the fastest tested Strassen program still wins.
The extra dense arrays cost 2.92 and 11.69 GiB respectively.

A separate [one-level signed experiment](matrix-multiplication/networks/sparse/compact/README.md)
at order 32,768 combines layout changes with the maps. It saves
**4.74%** against the fastest tested direct method for the same input
and output layout, and **10.61%** against original direct multiplication.
These results use 2,048-wide blocks on a permuted cycle. Direct wins
with preordered blocks or at width 1,024.

[Use the CuPy plans](matrix-multiplication/networks/locality/README.md#use-on-cuda) ·
[Dense results](matrix-multiplication/networks/locality/summary.csv) ·
[Sparse results](matrix-multiplication/networks/sparse/compact/summary.csv)

### Arithmetic and elapsed time on CUDA

The [count of the two timed schedules](matrix-multiplication/cuda-trials.md#counting-the-timed-schedules)
includes all the transforms and classical dot products. Positive percentages
favor D2 over HS2. The last two columns come from separate experiments.

| Order | Fewer scalar operations | GPU time saved, two-method repeat | GPU time saved, original three-way sweep on card 0 |
| ---: | ---: | ---: | ---: |
| 10,240 | 25.12% | −5.99% | −5.78% |
| 20,480 | 25.33% | 9.85% | 10.05% |
| 30,720 | 25.41% | — | 15.41% |
| 40,960 | 25.44% | — | 19.47% |

In the [Gaussian stage measurements](matrix-multiplication/networks/repeat-hs2/stages.csv),
the maps cost D2 an extra 23.35 ms at 10,240 while its products saved
17.87 ms. At 20,480 the products saved 151.64 ms and the extra maps
cost 89.88 ms. Six warm-ups per method still left D2 5.91% slower
at 10,240.

**Where the sign changes.** The original sweep jumped from 10,240
to 20,480. In [separate intermediate runs](matrix-multiplication/networks/crossover/README.md),
D2 lost 5.53% at 11,520 (0/16 wins) and saved 11.64% at 12,800
(16/16 wins) against two-strip Strassen. Savings varied with order,
reaching 8.22% at 15,360 and 11.48% at 17,920. D2 had the larger
relative error at each size. At 10,240 the best of three earlier
[alternative schedules](matrix-multiplication/networks/grouped/README.md)
still took 3.25% longer than Strassen.

The [single-file package check](matrix-multiplication/networks/repro/runs/package.csv)
reproduced the sign change over SSH, from −5.93% (0/16 wins) to
+9.94% (16/16). On the local M5 at 10,240 it saved 8.62% in 24/24
wins. Each check used the original inputs and execution orders.

The [single-file runner](matrix-multiplication/networks/repro/README.md)
includes the original crossover trials and the selected grid experiments.

### Repeating the two-method experiment

The [M5 replay](matrix-multiplication/networks/hexagon-replay/summary.csv)
used the original inputs, kernels, buffers and execution order. At 10,240
D2 again beat HS2 in **23 of 24 rounds**, saving **9.79% on the GPU**
and **9.65% on the wall clock**. Each of three input pairs contributed
four pairs of rounds. The two methods exchanged places within each pair.
A [further repeat](matrix-multiplication/networks/repeat-hs2/summary.csv)
saved 4.15% in 17 of 24 wins, with the same six output digests.
A [separate test with direct MPS](#apple-m5-at-order-10240) gave a
smaller margin over HS2.

RTX A6000 card 0 used two dense inputs and the same order of calls.
D2 [lost all 16 rounds at 10,240](matrix-multiplication/networks/d2-pairs-10240-a6000.json),
taking 5.82% longer than HS2. At 20,480, we tested each candidate
separately against HS2. The fused version changes the means of groups
of ten coordinates and undoes the change on the output.

| At 20,480 on CUDA | Median GPU time | HS2 time | GPU saved | Wins | Largest relative error |
| --- | ---: | ---: | ---: | ---: | ---: |
| [D2](matrix-multiplication/networks/d2-pairs-20480-a6000.json) | 567.86 ms | 629.71 ms | **9.83%** | 16/16 | 3.49 × 10⁻⁵ |
| [Fused change of means](matrix-multiplication/networks/fused-pairs-a6000.json) | 588.05 ms | 631.47 ms | **6.62%** | 16/16 | 2.33 × 10⁻⁵ |

For an application allowing relative Frobenius error of 3 × 10⁻⁵,
the fused program met that target on both inputs while saving about
42 ms over HS2. D2 exceeded it on both. HS2 gave smaller errors
still, at most 7.26 × 10⁻⁶. This illustrative target came from a
[separate accuracy study](#dense-products-with-a-limit-on-error).
The fused program requires 3.125 GiB beyond the 7.79 GiB common plan.

### Compressed sparse products

The [block-sparse study](matrix-multiplication/networks/sparse/diagnostics.md)
starts with only the nonzero blocks, skips absent paths in **both**
programs and stores only reachable outputs. Two fused levels saved
23.37% of arithmetic and 12.05% of GPU time with 4,096-wide blocks at
order 65,536. They used 21.44 GiB of workspace. The first measured
two-level saving in that sweep was 0.94% with 2,560-wide blocks at order 40,960. At width
2,304 they lost 16.37% despite similar arithmetic savings.
The [interactive comparison](matrix-multiplication/networks/sparse/comparison.html)
shows all 14 widths and both timing clocks. A [separate arithmetic count](matrix-multiplication/networks/orders/README.md)
gives 42.67% to 49.29% savings for D2 inside the blocks, including
all residual strips. Sparse D2 has no measured GPU timing here.

A [weighted grid with shared maps](matrix-multiplication/networks/sparse/depths.md#when-both-methods-share-the-maps)
saves **at least 23.24% of operations** for any support of full square
blocks of power-of-two side from 2,048, compared with every common
depth of shared Strassen. On the 16-group cycle at block side 2,048 the
[chosen weighted grid](matrix-multiplication/networks/bridge/grid/summary.csv)
saved 25.97% of operations against eight shared signed levels. On the
RTX A6000 the original grid took 44.96% longer. [Joining in registers](matrix-multiplication/networks/bridge/grid/sweep.md)
gave it a 3.34% win against that signed implementation. Fusing the last
signed split changed the comparison to 1,007.94 ms against 529.60 ms.
The register-join grid's kernels
reference 1.99 times as many FP32 data bytes in the [source count](matrix-multiplication/networks/bridge/grid/access.csv).
[Hardware counters](matrix-multiplication/networks/bridge/grid/traffic/README.md)
measured **632.67 GiB versus 334.62 GiB** through DRAM for the
two fused programs. Reads account for 296.90 GiB of the 298.04 GiB gap.
The [calibration](matrix-multiplication/networks/bridge/grid/traffic/scores.csv)
gave 7.40% relative RMS timing error when each order was withheld in
turn and measured DRAM bytes were supplied. [Estimating bytes before execution](matrix-multiplication/networks/bridge/grid/traffic/deployment.csv)
gave 11.90% error. Both predicted the faster program in 18 of 20 pairs.
In a [separate profile](matrix-multiplication/networks/bridge/grid/stages-16.json)
the grid spent 563.23 ms on the joins, products and path sums alone.
This exceeded the entire fused control in every round. Adding groups
at fixed block width leaves the arithmetic ratio unchanged.

[Projecting on chip](matrix-multiplication/networks/bridge/grid/traffic/README.md#shared-projection-on-the-cycle)
and removing intermediate copies reversed that result on the same cycle.
That grid saved [8.76% against fused depth eight](matrix-multiplication/networks/bridge/grid/traffic/cycle-pairs.csv).
[Cache tiling](matrix-multiplication/networks/bridge/grid/traffic/README.md#cache-tiling-on-the-same-cycle)
raised the saving to **32.69% against fused depth-eight Strassen**.
The tiled grid won all eight paired rounds, 356.62 ms versus 529.73 ms.
It saved 26.00% in a separate pair against the preceding grid with
identical output bytes. [Measured DRAM traffic](matrix-multiplication/networks/bridge/grid/traffic/tiled-transfer.csv)
fell from 297.94 to 186.47 GiB. The logical count fell by only 1.73%.
The original fit using both DRAM and L2 counters, trained without
this order, predicted 367.38 ms for the tiled grid, 3.02% above the
observed time. The pilot used the first of two seeds.

At that width the arithmetic
saved by sharing alone is 0.044% for one signed level and 12.86% for
the weighted grid. The latter's three FP32 arrays would take 213.42 GiB
if stored simultaneously. Streaming reduced weighted workspace to 28.71 GiB.

The [rank proof](matrix-multiplication/networks/sparse/theory.md#a-sharper-obstruction-for-the-two-measured-scalar-supports)
shows that each of the two irregular scalar CSR masks requires all
294,912 paths in the exact bilinear model. Reusing a fixed pattern
still saved 23.40% and 24.69% of wall time over 32 products relative
to fresh CuPy calls, including one plan build in each sequence. These follow-up experiments have
their own scripts and records outside the original single-file package.

### Multiplying block-tridiagonal matrices at the same sizes

Split each side into ten blocks. The left matrix is block tridiagonal.
The right matrix is dense, block upper triangular or block tridiagonal.
Five batches each produce two complete output block rows. All programs
receive the same arrays within a round and return a full dense output.

The [two-method comparisons](matrix-multiplication/networks/masked-pairs.csv)
on M5 and RTX A6000 card 1 measure two effects separately. Savings over HS2 include skipping zero
blocks. Savings over the path batch measure the extra contribution of
replacing groups of eight admissible products with seven. Each figure
uses two input pairs and 16 rounds per control.

| Order 10,240 | Paths → products | M5 vs HS2 | M5 vs paths | A6000 vs HS2 | A6000 vs paths |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense right | 280 → 255 | 58.24% | **5.94%** | 57.80% | **3.27%** |
| Upper triangular right | 154 → 144 | 76.11% | **2.30%** | 76.06% | **2.86%** |
| Tridiagonal right | 80 → 75 | 87.16% | **7.12%** | 86.84% | **1.05%** |

At 10,240 the circuit beat HS2 in every GPU round. Against the paths it
won **35 of 48 on M5 and 47 of 48 on A6000**. The largest gains over
HS2 come from using the masks.

At **20,480 on the A6000**, the packed circuit won all 48 rounds
against the path batch on both clocks. GPU savings against paths were
**5.82%, 4.04% and 3.89%** for dense, upper triangular and tridiagonal
right factors. With a dense right factor the circuit saved **15.71 ms**
per round by paired medians. Its largest relative error was 1.44 × 10⁻⁶,
compared with 8.11 × 10⁻⁷ for the paths.

### Dense formulas at order 3,072

We timed each recovered dense formula against one Strassen level,
with two methods per session. The 25-product tetrahedron took 54.01%
longer on [M5](matrix-multiplication/networks/dense-pairs-m5.json) and
71.54% longer on [A6000](matrix-multiplication/networks/dense-pairs-a6000.json).
The 23-product signed formula took 10.59% and 16.24% longer, respectively.
The tetrahedron gave the smallest error of the three.

### Recovering a block circuit

At order 3,072, tridiagonal times upper triangular blocks of width 1,024
give 14 admissible products. Replacing eight with seven leaves **13**.
After a [width sweep](matrix-multiplication/networks/block-comparison.csv)
we tested three fresh pairs in a four-method experiment. The path batch
already skips zeros. The direct libraries multiply the full matrices.

| Device | GPU saved vs paths | GPU wins vs paths | Wall saved vs paths | GPU saved vs direct library |
| --- | ---: | ---: | ---: | ---: |
| [Apple M5](matrix-multiplication/networks/thirteen-m5.json) | **1.99%** | 17/24 | 2.58% | 35.56% vs MPS |
| [RTX A6000](matrix-multiplication/networks/thirteen-a6000.json) | **3.46%** | 22/24 | 3.42% | 22.45% vs cuBLAS |

The largest relative Frobenius errors against FP64 were 9.47 × 10⁻⁷
for the circuit and 5.74 × 10⁻⁷ for the paths. At width 512, the earlier
GPU saving against paths was 6.57% on M5 and −4.95% on A6000.
[Audit the sweep](matrix-multiplication/networks/check_blocks.py) ·
[Check the three new pairs](matrix-multiplication/networks/confirm_thirteen.py)

At the same count of 13, [equilateral coefficients](matrix-multiplication/networks/triangle.py)
cut error by 13.57–13.65% on the two original pairs. They cost 4.22%
extra GPU time on M5 and 4.80% on A6000. With two tridiagonal inputs at
order 6,144, reducing 44 paths to 41 products saved
[2.91% on M5](matrix-multiplication/networks/band-m5.json) and
[0.84% on A6000](matrix-multiplication/networks/band-a6000.json).

### Dense products with a limit on error

In a [five-method CUDA study at 20,480](matrix-multiplication/networks/results/),
the change reduced median relative error from 3.484 × 10⁻⁵ to 2.324 × 10⁻⁵
at a 3.66% time cost over [D2](matrix-multiplication/direct-trials.md).
With a limit of 3 × 10⁻⁵ chosen after this experiment, the fused change
was **fastest among eligible methods in all 15 rounds**. It saved 6.69%
over HS2 and 21.09% over direct cuBLAS. The improvement in error can
reverse for inputs with nonzero means.
[Try a different error limit offline](matrix-multiplication/networks/cuda-accuracy.html).

### Adding a direct library call

#### Apple M5 at order 10,240

In a [three-way test](matrix-multiplication/networks/live-m5.json), D2
beat direct Metal Performance Shaders (MPS) in all 18 rounds, saving
**40.15% GPU and 40.08% wall time**. Against HS2 it won **9 of 18**,
saving **0.64%** on the GPU. This test reused the
[three confirmation inputs](matrix-multiplication/confirmation-trials/summary.csv).
Times rose across inputs in execution order. The margin over HS2
depends on the session and protocol.

| Method | Median GPU time | Median wall time | Largest relative Frobenius error vs FP64 |
| --- | ---: | ---: | ---: |
| Cyclic LITA (D2) | 700.74 ms | 704.96 ms | 3.53 × 10⁻⁵ |
| Two-strip Strassen (HS2) | 777.62 ms | 780.92 ms | 7.29 × 10⁻⁶ |
| Direct MPS | 1,198.90 ms | 1,204.56 ms | 1.81 × 10⁻⁶ |

#### CUDA on NVIDIA RTX A6000

At 40,960, **unmodified cyclic LITA (D2) took 4.014 s**, two-strip Strassen
took 4.993 s and direct cuBLAS took 6.181 s. The comparison includes input
maps, multiplication and output recovery on resident FP32 data with TF32 off.

| Order | D2 time saved vs two-strip Strassen | D2 time saved vs direct cuBLAS | D2 wins over both |
| ---: | ---: | ---: | ---: |
| 10,240 | −5.78% to −5.59% | −4.38% to −3.98% | 0/36 |
| 20,480 | 9.90% to 10.05% | 23.38% to 23.62% | 12/12 |
| 30,720 | 15.41% to 15.90% | 31.15% to 31.42% | 12/12 |
| 40,960 | **19.47%** | **35.05%** | **6/6** |

Ranges show the two cards’ median paired GPU savings in the original sweep.
At 40,960 the original trial used one input pair on one card and about
31 GiB of shared buffers. D2’s relative Frobenius error was 4.91 × 10⁻⁵,
compared with 1.03 × 10⁻⁵ for HS2 and 2.56 × 10⁻⁶ for cuBLAS.
A [new input](matrix-multiplication/networks/cuda-replay/) repeated
the loss at 10,240 and the wins at 20,480 and 40,960. At 40,960 it
saved **19.32% against HS2 and 34.88% against cuBLAS** in GPU time.

[Inspect the paired rounds offline](matrix-multiplication/networks/cuda-crossover.html)
· [CUDA protocol](matrix-multiplication/cuda-trials.md)
· [40,960 raw times](matrix-multiplication/cuda-scaling/n40960-20261225.json)

## From continuous potentials to matrix multiplication

The [companion paper](manuscript/harmonic.pdf) ([source](manuscript/harmonic.tex))
starts with a three-spoke resistor network. What does a multiplication
tensor determine when the entry names disappear?

* The [continuous inverse](matrix-multiplication/networks/order-three-inverse.md)
  recovers a tetrahedral 25-product formula from a distance potential.
* The [structural inverse](matrix-multiplication/networks/structure.md)
  recovers matrix factors and, for independent masks, a graph in unknown
  coordinates. [Dense and structured examples](matrix-multiplication/networks/structure.png)
* The [packing formulas](matrix-multiplication/networks/structured-cubes.md)
  give the maximum number of independent substitutions and the
  [product and coefficient costs](matrix-multiplication/networks/mask-tradeoffs.csv).
* The [arithmetic table](matrix-multiplication/networks/hexagon-bounds.csv)
  composes packings with six-coordinate circuits. At dense order
  40,960 a rank-48 outer step with weighted children saves at least
  **29.73% of arithmetic** over standard Strassen trees. In the three
  ten-block problems, from block side 8,192 the savings are at least
  **31.42%, 29.59% and 29.41%** for dense, upper triangular and
  tridiagonal right factors. The reference skips zeros and uses an
  independent Strassen tree per allowed path. The GPU tests use
  library leaves.

The [six-torsor timings](matrix-multiplication/cycle-gpu.md) illustrate why
arithmetic and timing need separate tests. At 8,192 that program beat
Strassen down to side eight by 27.95% and took 6.03 times as long as
three levels with library leaves.

The [Gram products note](gram/README.md) explores a separate question. Which symmetries can a 17-product scheme for $AA^T$ have?

## Check the arithmetic

From the repository root, run these checks with Python 3.14. They use the
standard library and require no GPU.

~~~sh
cd matrix-multiplication
python3 -B check_printed.py
python3 -B cycle_bound.py | cmp - cycle-bound.json
python3 -B -S networks/weighted_bound.py | cmp - networks/weighted-bound.json
~~~

The first command verifies the printed order-four circuit. The next two
recompute the original 24.17% and weighted 24.73% certificates. Each
successful comparison is silent.

[Audit the GPU results on a CPU](REPRODUCING.md#check-the-recorded-timings-without-a-gpu) ·
[Build the Sphinx docs](docs/) · [Research archive](RESEARCH.md)
