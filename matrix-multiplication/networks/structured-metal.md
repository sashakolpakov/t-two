# Matrix products on the Apple M5

At order 10,240 on dense inputs, cyclic D2 saved **8.62%** against
two-strip Strassen in the [full M5 trial used for §18](repro/runs/README.md#dense-trials-in-the-primary-table),
winning all 24 GPU rounds. The [earlier two-method sessions](#repeating-the-original-two-method-test)
gave 10.83% and 9.79% savings. Two [later checks](repro/runs/README.md#later-single-seed-metal-checks)
used only the first seed.
At the same order with known block masks, packing the supported products
saved [2.30% to 7.12% against a control using the same masks](#against-a-method-using-the-same-masks).
On smaller unmasked inputs, [both order-three candidates](#two-method-checks-at-order-3072)
took longer than one Strassen level.

All comparisons use resident FP32 inputs and require the full dense output.
We report the median of each method's times in milliseconds. To compute a
saving we pair times within rounds and take the median of
$100(1-t_{candidate}/t_{control})$. A negative saving is a loss.

## Two-method experiments at order 10,240

For [dense products](#a-separate-dense-product-at-order-10240) we repeated
the original D2 versus two-strip Strassen (HS2) comparison. We also ran
a different experiment at exactly the same order with known block masks.
For that experiment divide each matrix into ten rows and ten columns of
1,024-wide tiles. Set the left operand to block-tridiagonal form. On the
right, retain either all blocks, the upper triangle or another tridiagonal
band. The diagonal blocks are dense. Every method returns all 104,857,600
entries, including structural zeros.

We compare the packed algorithm with [HS2](hexagon-masks/) and with
[one product per supported path](hexagon-paths/) in **separate runs**.
Only two methods are loaded on the GPU for each comparison. HS2 performs
its ordinary dense calculation on the masked matrices, so the comparison
with it includes the benefit of skipping structural zeros. The path
control uses the same support, packer, batched Metal Performance Shaders
(MPS) calls and output layout
as the packed method. It tests what the seven-product substitutions add.

The [schedule](hexagon_masks.py) processes five pairs of output block
rows. Each pair owns all columns of those rows. The packing kernel writes
each signed input form once per product. The reconstruction kernel visits
each output entry of the current row pair once and writes zero for an
empty list. No sum crosses a pair boundary. This yields the following
counts of 1,024-wide matrix products.

| Right mask | Products by path | Packed products per pair of rows | Packed total |
|---|---:|---|---:|
| General | 280 | 45, 55, 55, 55, 45 | 255 |
| Upper | 154 | 42, 42, 31, 20, 9 | 144 |
| Tridiagonal | 80 | 12, 17, 17, 17, 12 | 75 |

Each cube replaces eight products by seven. The three masks admit 25, 10
and 5 of the selected cubes respectively, removing 8.93%, 6.49% and 6.25%
of the path products. The timed packed method pays for forming and
recombining the signed sums.

The 1,993.25 MiB pool includes both inputs and the full output at 400 MiB
each. Each of the two smaller work arrays takes 240 MiB, enough for 60
tiles. The third takes 313.25 MiB, enough for the 306.25 MiB right batch
of the original HS2 shader. MPS and the custom Metal kernels use the same
allocation in turn. The count excludes library internals, compilation,
temporary files and the independent FP64 validation.

For each right mask we start again with seeds 20261222 and 20261223,
draw the ordinary dense FP32 Gaussian entries and zero forbidden blocks.
One warm-up per method precedes eight rounds per input. In each
successive pair of rounds the two methods exchange positions. The clock
covers input preparation on the GPU, all products and output recovery,
with host submission and synchronization included on the wall clock.
Drawing inputs and setting masks are outside both clocks. After timing,
a replay must match the warm-up output hash and pass the full panelled
FP64 check at relative tolerance $2\times10^{-4}$. The packed output
must also match across the two comparisons on each input.

### Against two-strip Strassen

Each row combines 16 paired rounds from the two inputs. The packed method
won every round on both clocks. It also returned smaller relative errors
on these masked matrices. With two tridiagonal inputs we saved a median of 712.65 ms per resident product on the GPU.

| Right mask | Packed (ms) | HS2 (ms) | GPU saved | Host saved | Packed error | HS2 error |
|---|---:|---:|---:|---:|---:|---:|
| General | 344.39 | 839.39 | 58.24% | 57.91% | 1.02 × 10⁻⁶ | 1.02 × 10⁻⁵ |
| Upper | 195.75 | 815.62 | 76.11% | 76.00% | 9.19 × 10⁻⁷ | 1.04 × 10⁻⁵ |
| Tridiagonal | 105.07 | 820.86 | 87.16% | 87.05% | 9.08 × 10⁻⁷ | 1.20 × 10⁻⁵ |

The times are GPU medians. The error columns show the larger relative
Frobenius error over the two inputs. HS2 uses the same shader and the
same sequence of arithmetic operations as in the dense experiment.
Here its inputs have whole blocks set to zero. Compare the two programs
within each row, since the dense experiment uses different input values.

### Against a method using the same masks

For the second comparison the path method took HS2's place, with a fresh
set of timings. Both algorithms skip every forbidden path. They use the
same five row pairs, MPS batch interface and dense output layout. The
packed method reproduced its output hash from the HS2 comparison for
every seed and mask. The table gives separate GPU medians and the paired
savings on each clock. Each row again contains 16 rounds.

| Right mask | Packed (ms) | Path (ms) | GPU saved | GPU wins | Host saved | Host wins |
|---|---:|---:|---:|---:|---:|---:|
| General | 385.85 | 402.64 | 5.94% | 14/16 | 5.55% | 14/16 |
| Upper | 206.49 | 209.44 | 2.30% | 10/16 | 2.58% | 9/16 |
| Tridiagonal | 122.09 | 131.73 | 7.12% | 11/16 | 8.16% | 10/16 |

The path method had the smaller relative error on each pair. Its maximum
across all six pairs was $5.74\times10^{-7}$. This comparison estimates
the extra benefit of the substitutions once both implementations already
exploit the masks. The much larger percentages against HS2 also include
the work saved by skipping zero blocks.

## Four-way comparisons on smaller masks

The [four-way benchmark](structured_metal.py) compares the [packed coordinate cubes](structured-cubes.md) against three controls, using MPS for batched products. The left operand has a block-tridiagonal mask. Each occupied outer entry is a dense square tile, including entries of the tridiagonal and upper-triangular masks. The triangular constraint concerns the outer blocks.

| Outer order | Right mask | Structured tile products | Masked classical tile products |
|---:|---|---:|---:|
| 3 | Dense | 20 | 21 |
| 3 | Upper | 13 | 14 |
| 4 | Dense | 36 | 40 |
| 4 | Upper | 24 | 25 |

The first two variants use the same pack, batched MPS matrix multiply and unpack implementation. The structured variant builds the signed input and output forms from its actual gates. The masked classical variant packs only supported monomials and sums their products by output block. Both materialize the input operands of every tile product. The dense controls are one direct MPS multiplication on the full matrices, and one ordinary Strassen level using seven half-order MPS products. The latter also pays for packing and recombination.

### When the substitution pays

Each row combines two input pairs with eight paired rounds each. Times are
medians of individual GPU calls in milliseconds. A saving is the median
within-round percentage reduction in elapsed time for the packed algorithm.
A negative saving means the control was faster. A win counts a strictly
shorter packed time. The [complete table](m5-summary.csv) includes host
times, errors, absolute savings and the dense Strassen control.

| Leaf | Outer | Right | Packed (ms) | Path (ms) | MPS (ms) | vs path | Wins / 16 | vs MPS |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 64 | 3 | Dense | 0.052 | 0.052 | 0.037 | 0.69% | 9 | −40.64% |
| 64 | 3 | Upper | 0.043 | 0.042 | 0.037 | −4.67% | 5 | −15.70% |
| 64 | 4 | Dense | 0.084 | 0.076 | 0.071 | −10.57% | 2 | −18.30% |
| 64 | 4 | Upper | 0.063 | 0.060 | 0.073 | −4.29% | 5 | 15.79% |
| 128 | 3 | Dense | 0.212 | 0.203 | 0.181 | −3.23% | 2 | −18.49% |
| 128 | 3 | Upper | 0.154 | 0.149 | 0.180 | −3.55% | 5 | 13.55% |
| 128 | 4 | Dense | 0.365 | 0.352 | 0.362 | −1.80% | 6 | −2.63% |
| 128 | 4 | Upper | 0.242 | 0.231 | 0.361 | −5.01% | 2 | 32.85% |
| 512 | 3 | Dense | 3.462 | 3.605 | 3.468 | 4.01% | 11 | −3.91% |
| 512 | 3 | Upper | 2.723 | 2.914 | 3.908 | 6.57% | 13 | 31.46% |
| 512 | 4 | Dense | 5.103 | 5.357 | 5.747 | 4.00% | 12 | 11.45% |
| 512 | 4 | Upper | 3.197 | 3.291 | 5.744 | 4.81% | 11 | 43.89% |
| 1024 | 3 | Dense | 22.374 | 23.417 | 24.265 | 4.48% | 12 | 5.55% |
| 1024 | 3 | Upper | 14.256 | 14.846 | 23.249 | 2.61% | 12 | 36.69% |
| 1024 | 4 | Dense | 59.699 | 60.113 | 87.431 | 6.40% | 12 | 31.72% |
| 1024 | 4 | Upper | 38.541 | 40.887 | 84.020 | 4.20% | 12 | 55.32% |

At leaf widths 64 and 128 the path control won seven of eight row medians
and 92 of 128 rounds. At 512 and 1024 the packed method won all eight row
medians and 95 of 128 rounds. It also saved 2.41% to 6.04% on the host
clock in those eight rows, winning 94 rounds. The eight rounds on each input
are repeated timings of the same product.

At order 4,096 with the upper mask the packed method saved a median of
1.57 ms (4.20%) against the path control, winning 12 of 16 GPU rounds.
It saved 45.48 ms (55.32%) against MPS, winning all 16. Conversely at order
512 with the same masks, the 32.85% gain over MPS came with a 5.01% loss
to the path control. A comparison with direct MPS alone would miss that
reversal.

Across all 32 masked cases the largest relative Frobenius errors were
$1.06\times10^{-6}$ for the packed method, $5.74\times10^{-7}$ for paths,
$1.85\times10^{-6}$ for one Strassen level and $9.23\times10^{-7}$ for MPS.

### Three fresh pairs for the thirteen-product circuit

After the width sweep we fixed the tridiagonal left input, block-upper right
input, outer order three and leaf width 1024. A [separate run](thirteen-m5.json)
used new seeds 29601–29603 and the same eight-round design. The signed
circuit beat the path control in 17 of 24 GPU rounds. Its paired median saving
was 1.99%, or 0.277 ms. The three seed medians were 2.17%, 1.53% and 1.12%.
On the host clock it won 15 rounds, saving 2.58% overall. The second seed
had a small host loss of 0.16%.

| Method | Median GPU time (ms) | Median host time (ms) | Largest relative error |
|---|---:|---:|---:|
| Signed 13 | 14.431 | 16.625 | 9.47 × 10⁻⁷ |
| Path 14 | 14.395 | 17.509 | 5.74 × 10⁻⁷ |
| One Strassen level | 24.429 | 25.725 | 1.52 × 10⁻⁶ |
| Direct MPS | 22.763 | 23.886 | 8.11 × 10⁻⁷ |

The path method has a slightly lower separate GPU median. Sorting the 24
samples from each method independently discards the pairing. Comparing
times within each round favors the signed circuit. It also beat both dense
controls in every round on both clocks, saving 35.56% of GPU time against
MPS and 41.75% against one Strassen level.

### What the equilateral triangle changes

The product count stays at thirteen. On the two-by-two cube we replaced
the signed stencil by the [equilateral formula](triangle.py), leaving the
six remaining paths intact. The exact expansion checks the coefficients in
$\mathbb Q(\sqrt{3})$. The [Metal implementation](triangle_metal.py) keeps
the signs in the block addresses and multiplies each read by its FP32
magnitude before accumulation, including during output recovery.
This [four-way run](triangle-m5.json) reused the two original order-3,072
upper-mask input pairs and the same signed and path kernels.

| Method | Median GPU time (ms) | Relative error on 29511 | Relative error on 29513 |
|---|---:|---:|---:|
| Equilateral 13 | 14.440 | 8.179 × 10⁻⁷ | 8.182 × 10⁻⁷ |
| Signed 13 | 14.076 | 9.463 × 10⁻⁷ | 9.476 × 10⁻⁷ |
| Path 14 | 14.533 | 5.734 × 10⁻⁷ | 5.737 × 10⁻⁷ |
| Direct MPS | 22.389 | 8.105 × 10⁻⁷ | 8.105 × 10⁻⁷ |

The triangle reduced relative error by **13.57% and 13.65%** against the
signed formula. It took 4.22% more GPU time and 4.03% more host time.
Against paths it split the rounds 8–8 with a 0.05% GPU loss. The path
calculation gave the smallest errors. The signed formula saved 3.36%
of GPU time against paths, winning 13 of 16 rounds in this comparison.

### Both inputs block-tridiagonal

For two tridiagonal masks, admissible paths satisfy $|i-h|\le1$ and
$|h-j|\le1$. At each even start $0\le s < q-1$ use indices $(s,s+1)$ in all three
slots for one seven-product cube. There are $9q-10$ paths, since the two
boundary inner indices contribute four paths each and each other index
contributes nine. The packed algorithm removes $\lfloor q/2\rfloor$
products. The [band test](band_metal.py) uses width 1024, seeds 29511 and
29513, the same four methods and the same dense output requirement.

| Order | Packed / path count | Packed (ms) | Path (ms) | Strassen (ms) | MPS (ms) | GPU saving vs path | Host saving vs path |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 24 / 26 | 38.606 | 40.472 | 81.309 | 82.584 | 3.49% | −0.48% |
| 6,144 | 41 / 44 | 59.182 | 60.155 | 235.196 | 259.159 | 2.91% | 3.48% |

These [GPU medians](band-m5.json) give two different practical outcomes.
At 4,096 the packed method won 12 of 16 GPU comparisons against paths but only seven
on the host clock. At 6,144 it won 15 of 16 on both clocks. The median
paired savings at 6,144 were 1.87 ms against paths and 199.68 ms against
direct MPS. Both packed and path methods exploit the two masks. The largest
relative error at 6,144 was $9.33\times10^{-7}$ for packed and
$5.74\times10^{-7}$ for paths.

## Dense order-three suite

All nine blocks in each input are dense. The [tetrahedral construction](order-three-cubature.md) uses the trace product plus 24 ordered triples of distinct vertices. Its peripheral measurement coefficients are $0$ or $\pm1/2$. The packer makes each signed sum and scales it by one half. The output pass applies the third half to that product before accumulation. The central trace has coefficient one in every slot. The [BILR construction](../check.py) supplies two cubes and seven cyclic triples for 23 products, using integer coefficients. Both implementations transpose the third factor's block indices when converting the trace tensor to a matrix output. Direct MPS and one Strassen level complete the four-way dense comparison. All transformed methods use the same pack, batched MPS and unpack path.

| Order | Leaf | Tetrahedron (ms) | BILR (ms) | Strassen (ms) | MPS (ms) |
|---:|---:|---:|---:|---:|---:|
| 192 | 64 | 0.121 | 0.071 | 0.066 | 0.037 |
| 384 | 128 | 0.468 | 0.273 | 0.233 | 0.175 |
| 1,536 | 512 | 6.448 | 4.231 | 3.584 | 2.686 |
| 3,072 | 1024 | 40.019 | 31.062 | 29.412 | 27.456 |

At order 3,072 the tetrahedron took 50.79% more GPU time than MPS and BILR
took 12.26% more by paired ratios. The largest relative errors across all
eight dense cases were $1.16\times10^{-6}$ for the tetrahedron,
$1.57\times10^{-6}$ for BILR, $1.41\times10^{-6}$ for one Strassen level
and $9.92\times10^{-7}$ for MPS.

### Two-method checks at order 3,072

For each of the same dense inputs at width 1024 we ran two
[separate comparisons](dense-pairs-m5.json). Each Metal plan contained
one order-three candidate and a single dense Strassen level. In both
comparisons the candidate used 1,024-wide products and Strassen used seven
1,536-wide products. Each plan had 408 MiB of shared buffers, one warm-up
per method and eight timed rounds per seed. The two methods swapped places
in each consecutive pair of rounds. We checked the full FP64 reference
and required the post-timing replay to match the warm-up hash.

| Candidate | Candidate (ms) | Strassen (ms) | GPU time saved | Host time saved | GPU wins |
|---|---:|---:|---:|---:|---:|
| Tetrahedron, 25 products | 34.095 | 21.799 | −54.01% | −53.11% | 0/16 |
| BILR, 23 products | 22.857 | 21.271 | −10.59% | −10.25% | 1/16 |

Each row reports two GPU medians and the median paired percentage
reductions. The Strassen baseline was timed afresh in each row. It won
both comparisons on elapsed time. The tetrahedral program had a smaller
maximum relative error than Strassen on these inputs, $1.16\times10^{-6}$
versus $1.41\times10^{-6}$. BILR reached $1.57\times10^{-6}$.

## Four-way timing protocol

Each complete method occupies one serial Metal command buffer. Input transforms and packing, multiplication, and full output recovery are included whenever required by that method. Input creation, buffer allocation, code compilation and host validation precede or follow the measured interval. The driver records both command-buffer GPU time and host time from encoding through completion. The four-way runs use two warm-ups per method and eight paired rounds. Each cycle of four rounds balances the methods across positions and ordered adjacent method pairs. A deterministic shuffle changes the cycle order. The raw result preserves all rounds, paired order and median within-round ratios.

## Validation and scope

The two width sweeps on a 10-core Apple M5 with macOS 26.4.1 use leaf widths
[64 and 128](structured-m5.json) and [512 and 1024](structured-m5-large.json).
Both runs use the same gate generator, shaders parameterized by size, compiler
settings, GPU driver and seeds 29511 and 29513. Each input starts with two
independent Gaussian FP32 matrices. The masked cases set the forbidden blocks
to zero. Reusing a seed across masks preserves the values on their common support.

A coefficient check expands every gate, including the three factors of one half
for peripheral tetrahedral terms. A CPU replay computes the packed FP32 products
and recovers all entries. On the GPU each method starts with a NaN-filled
destination. The driver saves the first warm-up result for comparison with a
full FP64 matrix product on the CPU. All entries must be finite and relative
Frobenius error must be at most $3\times10^{-5}$. The three packed batches
require $12rk^2$ bytes for $r$ products of side $k$. The runner reserves
enough space for the largest batch in that comparison and reuses it for
the others. Direct MPS needs only the inputs and destination.

The [earlier CPU-only evidence](structured-metal-local.json) includes a Metal
device creation failure. Its 20 CPU replays are separate from the two width
sweeps, three fresh pairs, four band cases and two triangle cases measured here.

## A separate dense product at order 10,240

The [three-way replay](live-m5.json) uses the [order-20 cyclic schedule
D2](../direct-trials.md), three-level two-strip Strassen HS2 and direct MPS.
D2 and HS2 use custom Metal kernels. This comparison reuses the three
[confirmation inputs](../confirmation-trials/summary.csv) with seeds
20261222–20261224, along with the frozen kernels. Adding direct MPS changes
the timing design. We use all six permutations of the three methods per pair,
in shuffled order, after one warm-up each. The 18 rounds are kept separate
from the earlier 24 two-way rounds.

Together the shared buffers take 1,993.25 MiB, including original inputs and
output. This figure excludes validation, compilation and library allocations.
The host hashes each warm-up result after a NaN prefill, times the six
rounds and runs each method again after timing with another NaN prefill.
Validation requires matching warm-up and replay hashes, finite output and a
relative Frobenius error below $2\times10^{-4}$ against all 104,857,600
entries of a panelled FP64 reference. The common buffer limit and looser
error limit distinguish this trial from the small block circuits.

| Seed | D2 (ms) | HS2 (ms) | MPS (ms) | D2 vs HS2 | D2 vs MPS |
|---:|---:|---:|---:|---:|---:|
| 20261222 | 547.79 | 542.77 | 903.24 | −1.70% | 38.86% |
| 20261223 | 700.74 | 778.90 | 1,198.90 | 4.84% | 41.77% |
| 20261224 | 767.02 | 830.91 | 1,534.31 | 6.44% | 50.33% |
| All 18 rounds | 700.74 | 777.62 | 1,198.90 | 0.64% | 40.15% |

Each time is a median on the GPU clock. All three medians increased in run
order, so dividing the two pooled medians would give a misleading estimate
of the saving. The percentages use the median of $100(1-t/t_{control})$
over paired rounds. Against direct MPS, D2 saved a median of **479.43 ms**
on the GPU and **471.01 ms** from encoding through completion (40.08%).
It won every round on both clocks. HS2 also won every round against direct
MPS, saving 39.78% on the GPU. D2 and HS2 split their comparison 9–9 on
both clocks. The earlier two-way test found a 10.83% GPU saving for D2
over HS2. The three-way replay gives little evidence for choosing between
them by speed.

Maximum relative errors across these three inputs were $3.53\times10^{-5}$
for D2, $7.29\times10^{-6}$ for HS2 and $1.81\times10^{-6}$ for MPS.
D2 and HS2 reproduced the original confirmation output hashes on each pair.
Memory pressure samples stayed at level 1 throughout.

### Repeating the original two-method test

In the original experiment D2 beat HS2 in **23 of 24** paired GPU rounds,
saving **10.83%**. Repeating the same two-method experiment on 25 December
gave **23 of 24** wins and **9.79%** savings. Neither session included
a direct MPS call. The 9–9 split above belongs to the separate three-way
comparison. The timing designs and sessions differ, so the data cannot
identify which change caused the smaller margin.

| Session | D2 (ms) | HS2 (ms) | GPU saving | Host saving | Wins on each clock |
|---|---:|---:|---:|---:|---:|
| [22 December, original](../confirmation-trials/summary.csv) | 962.51 | 1,079.12 | 10.83% | 10.59% | 23/24 |
| [25 December, repeat](hexagon-replay/summary.csv) | 745.69 | 827.93 | 9.79% | 9.65% | 23/24 |

The [replay script](hexagon_replay.py) calls the original confirmation
runner with a separate output directory. Both methods had one warm-up
per input. In each of four pairs of rounds the methods exchanged positions.
The seeds, matrix hashes, source and shader hashes, buffer sizes and order
all matched the original. All six outputs reproduced their original hashes
and passed full FP64 validation. Across the three seeds in order, D2 saved
10.23%, 11.60% and 6.80% on the GPU. The original first and third trials
reached VM pressure level 2. All repeat samples stayed at level 1.

## Reproduction

From `matrix-multiplication/networks` on macOS arm64 with Python 3.14.6
and NumPy 2.4.4, check the stored records and recompute the
[summary](m5-summary.csv) without a Metal device. The audit compares Gaussian
input bytes exactly. Other platforms can round a few draws differently.

```sh
python3 -B m5_trials.py --check | cmp - m5-summary.csv
python3 -B hexagon_replay.py --check
python3 -B dense_pairs_metal.py --check
python3 -B hexagon_masks_metal.py --check
python3 -B hexagon_paths_metal.py --check
```

The checks regenerate the input streams and plans, verify the source
hashes, replay the smaller structured products on CPU and recompute
paired statistics from the raw clocks. Recomputing the measured GPU errors requires fresh hardware
output. For a hardware run use macOS with Metal, Xcode command-line tools
and several GiB of free space. Keep the published records in place for
input and source comparisons. Choose unused output names and run each
measurement separately.

```sh
python3 -B structured_metal.py --output small.json
python3 -B live_metal.py --output dense.json
python3 -B m5_trials.py --large --output large.json
python3 -B confirm_thirteen.py --device M5 --output fresh.json
python3 -B band_metal.py --output bands.json
python3 -B triangle_metal.py --output triangle.json
python3 -B hexagon_replay.py --replay new-two-way
python3 -B dense_pairs_metal.py --output dense-pairs.json
python3 -B hexagon_masks_metal.py --run new-masks
python3 -B hexagon_paths_metal.py --run new-paths
```

The [masked HS2 run](hexagon_masks_metal.py) and [path run](hexagon_paths_metal.py)
accept `--masks` and `--seeds` to select cases. The path run checks the
packed output hashes against the stored HS2 comparison. Each script
verifies completed records before skipping them. Use separate output
directories for the two controls.

The [large-case wrapper](m5_trials.py) calls the original benchmark with
larger tile sizes and unchanged seeds, masks and timing order. Use
`structured_metal.py --cpu-only --output plans.json` for the small CPU
validation alone. Use [live_metal.py](live_metal.py) with `--check-plan`
to verify the dense input streams and the D2 and HS2 sources without timing.

For a joint audit of both devices, run `python3 -B confirm_thirteen.py`,
`python3 -B band_cuda.py` and `python3 -B triangle_cuda.py`. Without output
arguments these scripts read the M5 and A6000 records and print the paired
results without using a GPU.
