# t-two research archive

[From continuous potentials to matrix multiplication · 87 pages](manuscript/harmonic.pdf) ·
[Companion TeX](manuscript/harmonic.tex) ·
[Tensor–torsor paper](manuscript/labels.pdf) ·
[Short paper TeX](manuscript/labels.tex) ·
[53-page technical reference](manuscript/balanced-products.pdf) ·
[Reproduce the experiments](REPRODUCING.md)

## Independent checks of the grouped and tiled schedules

The [new trials](matrix-multiplication/networks/bridge/grid/leaf10/confirmation.md)
keep the two dense grid selections, sparse support family and fused tree
depths fixed. After tuning we changed both the seeds and the card per order.
At 16,384, 20,480 and 32,768, respectively, the grid saved 60.88%,
57.27% and 32.88% against the deep fused trees. In separate
rounds on identical inputs it took 5.12×, 4.30× and
7.19× the direct time. The direct comparisons include direct
cuBLAS at two dense orders and a path-based sparse program. These
data are outside the original sweep, the hardware fit and the paper's
tables. The arithmetic reference is selected by operation count. The
tests do not optimize the Strassen stopping depth for time.

## A Tensor–Torsor Approach to Matrix Multiplication

[Hexagon 2612.05811v3](https://hexagonmath.org/2612.05811v3) is the
reference for the dense experiments. The [submitted source](manuscript/labels.tex)
has SHA-256 `bc0f4b50ef5f682d1e37cfc580ecb9757593c1bba8b7814d499f38cb1f6104c8`.
The short paper uses two constructions.

* **Arithmetic.** For every integer order from 8,192 onward, a family
  built from six cyclic torsors and a rank-48 outer step saves at least
  **24.17%** against the specified standard Strassen trees, even when
  children can stop independently.
* **Apple M5.** The cyclic schedule for the order-20 LITA lift (D2)
  saved **10.83% of GPU time** against two-strip Strassen (HS2) at
  order 10,240. D2 needed 1,975 MiB. The shared pool for the
  [original comparison](matrix-multiplication/confirmation-trials/summary.csv)
  took 1,993.25 MiB.
* **NVIDIA RTX A6000.** The [CUDA port](matrix-multiplication/cuda-trials.md)
  lost at 10,240 and saved 9.90–10.05% against HS2 at 20,480. At 40,960
  D2 saved **19.47% against HS2 and 35.05% against direct cuBLAS**.
  The shared pool at the largest order took 31.14 GiB. Validation and
  library allocations are additional.

The distinction matters. At 8,192 the six-torsor program beat deep
Strassen by 27.95% yet took 6.03 times as long as three levels with
MPS leaves. The [measurements](matrix-multiplication/cycle-gpu.md)
explain why we looked for a schedule with larger products.

## Arithmetic in the CUDA programs

[Proposition 25](manuscript/harmonic.pdf#page=63) counts both timed
outer schedules with classical dot products. For m = n/20 and h = n/8,
D2 costs (7980m + 30121)m² and HS2 costs (686h + 1331)h².
The [source counter](matrix-multiplication/networks/repro/counts.py)
charges every occurrence of a map, including accumulation and scaling.
The resulting savings increase from 25.12% at 10,240 to 25.44% at
40,960. These figures describe D2 and HS2 alone. The [selection audit](matrix-multiplication/networks/bridge/README.md)
checks which measurements actually execute the weighted choices in
Sections 16 and 20 of the paper.

At dense order 10,240 the [uncut grid of digit length 32](matrix-multiplication/networks/bridge/grid/selected-10240.csv)
used 28.35% fewer operations and saved 24.79% of CUDA time against
the depth-ten signed tree. All eight paired rounds favored the grid.
The saved time is specific to that control. The much shallower HS2
timing was lower in a separate study. A different prefix over seven
smaller grids was [excluded](matrix-multiplication/networks/bridge/grid/excluded/README.md) because it
changed the selection.

The [dense sweep](matrix-multiplication/networks/bridge/grid/sweep.md) holds the selected grid at
digit length 32 and weight 5 from 8,192 through 20,480. At 10,240,
the first-digit bands saved 21.69% against the original depth-ten
schedule and took 50.84% longer against the version with its final
split fused. This separates the choice of a tree from the implementation
of its leaves. At 16,384 the arithmetic advantage was 29.33% against
eleven levels, with 54.25% of GPU time saved against the original and
20.20% saved against the fused implementation. At 20,480 these
time savings were 52.01% and 7.99%, respectively.

A [follow-up at the two largest orders](matrix-multiplication/networks/bridge/grid/leaf10/README.md)
keeps the selector, leaf sizes and the fused signed control. The
point-product kernel grew by a factor of 2.01 while all other stages
combined grew by 1.60. Moving both first projections on chip
removed 36.92% of logical FP32 references. Grouping prefixes brought
consumers of the same projected input closer together. At 16,384
and 20,480 the resulting GPU savings over the fused tree were
60.64% and 57.32%. All output bytes matched the earlier runs.

On [Apple M5](matrix-multiplication/networks/bridge/grid/m5/shuffle.md) fusing the
width-2,048 grid saved 39.00% against the same grid before fusion.

The [Gaussian profile](matrix-multiplication/networks/repeat-hs2/stages.csv)
measured the additional time D2 spends on maps and the time it saves
in products. At 10,240 those figures were 23.35 and 17.87 ms. At
20,480 they were 89.88 and 151.64 ms. The independent whole-call
repeat gave −5.99% and +9.85% savings over HS2, respectively.
The [packaged run](matrix-multiplication/networks/repro/runs/package.csv)
matched the inputs and errors of that repeat. On the A6000 it gave
−5.93% at 10,240 and +9.94% at 20,480. The M5 session gave +8.62% at
10,240. [Reproduce these tables or run the programs](matrix-multiplication/networks/repro/README.md).

## Reducing the cost per product

At a fixed order, [interleaving operand maps and overlapping recovery](matrix-multiplication/networks/locality/README.md)
saved 14.60% against original D2 at 10,240 and 15.21% at 5,120. At
10,240 the change saved 9.94% against original HS2. Applying the
[same FP32 choice](matrix-multiplication/networks/leaf_tune/README.md) to HS2
reduced the margin to 0.05%, with eight GPU wins each. At 5,120
original HS2 beat both. D2 needed extra buffers for the 3,990 products.

[Six strided batches](matrix-multiplication/networks/sparse/compact/README.md)
use the input maps to reorder the cycle. At width 2,048 one level saved
4.74% against a matched direct program on the original data layout.
When the direct program could start and end with its preferred layout
it won every round. These tests distinguish the value of combining
the maps and layout changes from the arithmetic savings alone.

## How block width changes the GPU result

A [finer CUDA sweep](matrix-multiplication/networks/crossover/README.md)
found that D2 lost to HS2 in 16/16 rounds at 11,520 and won 16/16 at
12,800, saving 11.64%. At 10,240, [changing the schedule](matrix-multiplication/networks/grouped/README.md)
preserved the exact D2 output. Grouping the input maps reduced the
penalty to 3.25% in a separate trial.

With [two sparse inputs](matrix-multiplication/networks/sparse/diagnostics.md),
the control skips absent paths. Applying two signed levels to the stored
blocks saved 23.37% of arithmetic and 12.05% of GPU time at width 4,096.
The [exact counts](matrix-multiplication/networks/sparse/depths.md)
also cover D2 on arbitrary block supports. The GPU trials of signed
levels use a different circuit from D2. The [table by order](matrix-multiplication/networks/orders/README.md)
also counts D2 on the leading square of each block with direct
evaluation of the rest. At width 2,048 this saves 48.50% of direct
sparse arithmetic. D2 costs 27.03% more than eight shared signed levels.
The [weighted circuit](matrix-multiplication/networks/sparse/depths.md#when-both-methods-share-the-maps)
saves 25.97% against those eight levels. Theorem 26 gives a uniform
23.24% saving for arbitrary supports and power-of-two block sides from
2,048 against any common signed depth. The [calculation](matrix-multiplication/networks/sparse/weighted-cycle.csv)
charges each map once per block. The [CUDA measurement](matrix-multiplication/networks/bridge/grid/summary.csv)
of that weighted choice took 1,512.53 ms against 1,043.45 ms for eight
signed levels. [Fusing the joins](matrix-multiplication/networks/bridge/grid/sweep.csv) reduced the
weighted time to 1,008.48 ms and won eight rounds against that control.
The register-join grid lost all eight against fused depth eight. On this cycle,
the [data access count](matrix-multiplication/networks/bridge/grid/access.csv) gives 648.02 GiB versus
325.64 GiB of FP32 array references. The break-even price of about 0.3344
operations per logical byte follows from
the linear sensitivity test in [§20.15](manuscript/harmonic.pdf#page=73).
These references depend on the schedule.

The [counter study](matrix-multiplication/networks/bridge/grid/traffic/README.md)
measures the same complete programs. On the cycle, the two fused programs
move 632.67 and 334.62 GiB through DRAM, giving a break-even price of
0.3617 operations per DRAM byte. The [timing fits](matrix-multiplication/networks/bridge/grid/traffic/scores.csv)
estimate nonnegative prices on 27 schedules and withhold whole orders.
The DRAM fit gives 1.506 ps/byte and zero incremental arithmetic weight.
Its held-order relative RMS error is 7.40%. [Predicting traffic from source counts](matrix-multiplication/networks/bridge/grid/traffic/deployment.csv)
gives 11.90% timing error with a conversion per schedule family.
At dense order 2,048 the banded grid has lower arithmetic and DRAM
traffic but takes longer than the staged signed tree. No positive
price on these two resources can order that pair correctly.
The [shared projection](matrix-multiplication/networks/bridge/grid/traffic/README.md#shared-projection-on-the-cycle)
retains every point and signed reduction. Folding the first test map into
the product kernel and skipping signed copies cuts logical traffic to
361.62 GiB. It beat the fused tree in all eight pairs, saving 8.76%
at the same 25.97% arithmetic advantage. [Grouping neighboring prefixes](matrix-multiplication/networks/bridge/grid/traffic/README.md#cache-tiling-on-the-same-cycle)
raised this saving to 32.69% while preserving all output bytes. The
two grids differ by 1.73% in logical references and 37.41% in measured
DRAM traffic. At this order, the unchanged two-counter fit predicted
30.41% saved against the tree. Direct paths took 50.99 ms against
357.95 ms for the tiled grid in a separate pair. Sparse D2 remains
an arithmetic estimate. For the two irregular scalar
supports, a [rank bound](matrix-multiplication/networks/sparse/theory.md#a-sharper-obstruction-for-the-two-measured-scalar-supports)
proves all 294,912 products necessary on each mask. Reusing index data
saved time after repeated calls on those supports.

## Repeating the two-method comparison

[Inspect every round offline](matrix-multiplication/networks/paired-products.html) ·
[All 26 paired results](matrix-multiplication/networks/paired-products.csv)

The [second M5 session](matrix-multiplication/networks/hexagon-replay/)
repeats the original D2 and HS2 calls at 10,240 with the same inputs,
sources, shaders, memory budget, output bytes and randomized execution
order. Each input gives four pairs of rounds. Within each pair the
programs exchange places. Across the 24 paired GPU measurements,
D2 again won 23, saving **9.79% GPU and 9.65% wall time**. The
[per-input GPU savings](matrix-multiplication/networks/hexagon-replay/summary.csv)
were 10.23%, 11.60% and 6.80%. The two sessions share all three inputs,
so the repetition measures session variation. The
[three-way MPS test](#adding-direct-mps-on-the-same-input-pairs)
also changes the method order. A
[further two-way session](matrix-multiplication/networks/repeat-hs2/inputs.csv)
saved 4.15% overall on M5, with per-input savings of −3.17%, 6.69% and 6.38%.

The two-method CUDA trials used RTX A6000 card 0 for the dense
comparisons and card 1 for the masked products. At
[10,240 on CUDA](matrix-multiplication/networks/d2-pairs-10240-a6000.json),
D2 lost all 16 rounds against HS2 on both clocks, taking 5.82% longer
by paired GPU medians. At [20,480](matrix-multiplication/networks/d2-pairs-20480-a6000.json)
the programs took 567.86 and 629.71 ms respectively. D2 won all 16
rounds, saving 9.83% on each clock and 61.83 ms in paired GPU time.
Its maximum relative error was 3.49 × 10⁻⁵.

In a [separate two-method CUDA session](matrix-multiplication/networks/fused-pairs-a6000.json)
at 20,480, the fused harmonic change of means took 588.05 ms against
631.47 ms for HS2. It saved 6.62% and won 16 of 16 rounds on each clock.
The two inputs gave GPU savings of 6.72% and 6.47%, respectively.
The largest relative error was 2.33 × 10⁻⁵ against 7.26 × 10⁻⁶ for HS2.
This comparison uses the same input seeds and execution order as the
two-method D2 test. On those inputs the fused version cut D2's error by
33.33% and 33.24%. Both results passed the illustrative 3 × 10⁻⁵ limit.
The two extra FP32 inputs require 3.125 GiB for this order. The separate
five-method experiment below compares the fused and unmodified programs
in the same rounds.

### Matching the original orders on masked inputs

Keep the two-method timing order and the shared pool size from
Hexagon. Split each side into ten blocks and use a tridiagonal left
factor. The masks retain the same allowed dense blocks within each
round. Seeds 20261222 and 20261223 each give eight paired rounds.
Each batch owns two full output block rows. Three temporary arrays
of at most 60 blocks take 720 MiB at width 1,024 or 2,880 MiB at
width 2,048, reusing the shared buffer pool.

The dense HS2 comparison charges Strassen for every zero block. For
a second control we use one product per admissible path, with the
same batching and output layout as the packed circuit. Compare the
[Metal HS2](matrix-multiplication/networks/hexagon-masks/) and
[Metal path](matrix-multiplication/networks/hexagon-paths/) sessions
or the [CUDA tests](matrix-multiplication/networks/masked-pairs-cuda/).
The [pooled table](matrix-multiplication/networks/masked-pairs.csv)
keeps each two-method comparison separate. The
[checker](matrix-multiplication/networks/check_masked_pairs.py)
also checks the input and error records from an earlier
[four-method CUDA comparison](matrix-multiplication/networks/hexagon-masks-cuda/).
That preliminary session contributes no times to the table.

| Device | Order | Right factor | GPU saved vs HS2 | GPU saved vs paths | Wall saved vs paths | GPU wins vs paths |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| M5 | 10,240 | Dense | 58.24% | 5.94% | 5.55% | 14/16 |
| M5 | 10,240 | Upper triangular | 76.11% | 2.30% | 2.58% | 10/16 |
| M5 | 10,240 | Tridiagonal | 87.16% | 7.12% | 8.16% | 11/16 |
| A6000 | 10,240 | Dense | 57.80% | 3.27% | 3.29% | 16/16 |
| A6000 | 10,240 | Upper triangular | 76.06% | 2.86% | 2.84% | 16/16 |
| A6000 | 10,240 | Tridiagonal | 86.84% | 1.05% | 1.10% | 15/16 |
| A6000 | 20,480 | Dense | 59.58% | 5.82% | 5.82% | 16/16 |
| A6000 | 20,480 | Upper triangular | 77.19% | 4.04% | 4.04% | 16/16 |
| A6000 | 20,480 | Tridiagonal | 87.93% | 3.89% | 3.89% | 16/16 |

For example, with the upper triangular right factor on the M5 the
GPU medians were 195.75 ms and 815.62 ms in the HS2 test, compared
with 206.49 ms and 209.44 ms in the path test. The packed program
produced matching output hashes in both sessions. The discrepancy
between those two packed timings is larger than the marginal gain
from reducing the product count. Comparing within each round is
essential.

At 20,480 on the A6000 the packed circuit saved a paired median
15.71, 6.07 and 3.07 ms against the paths on the GPU, respectively.
It won all 48 comparisons against the paths on both clocks. Across
these three masks the largest relative Frobenius errors were
1.44 × 10⁻⁶ for the circuit, 8.11 × 10⁻⁷ for the paths and
1.19 × 10⁻⁵ for HS2. Only two input pairs underlie each row.

### Testing the two dense formulas separately

With no structural zeros at 3,072, the [Apple M5](matrix-multiplication/networks/dense-pairs-m5.json)
and [RTX A6000](matrix-multiplication/networks/dense-pairs-a6000.json)
ran one Strassen level against each candidate separately. The dense
sweep supplied the inputs and maps. Each session used two inputs, one
warmup per method and four pairs of reversed rounds per input. Each
control median belongs to its own comparison.

| Device | Candidate | GPU ms | Strassen ms | GPU saved | Wall saved | GPU wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M5 | Tetrahedron (25) | 34.095 | 21.799 | −54.01% | −53.11% | 0/16 |
| M5 | BILR (23) | 22.857 | 21.271 | −10.59% | −10.25% | 1/16 |
| A6000 | Tetrahedron (25) | 5.216 | 3.057 | −71.54% | −71.05% | 0/16 |
| A6000 | BILR (23) | 3.518 | 3.047 | −16.24% | −16.09% | 0/16 |

The largest relative errors on each device were 1.16 × 10⁻⁶ for
the tetrahedron, 1.41 × 10⁻⁶ for Strassen and 1.57 × 10⁻⁶ for BILR.
The tetrahedron reduced error on these inputs at a substantial cost.

## Inferring the block sizes and sparsity graph

The [structural inverse](matrix-multiplication/networks/structure.md) derives the possible uniform matrix factors of a trilinear tensor from its three transfer algebras. For independent entry masks the [exact solver](matrix-multiplication/networks/structure_inverse.py) recovers the graph up to relabeling and splitting disconnected links. At order four, changing the right input of a tridiagonal product from dense to upper triangular cuts the number of coordinate paths from 40 to 25 and the number of role-preserving permutations from 48 to one. [Graph comparison](matrix-multiplication/networks/structure.png) · [Constructed circuits](matrix-multiplication/networks/structured-cubes.md)

## From continuous potentials to matrix multiplication

The [companion paper](manuscript/harmonic.pdf) derives the graph inverse,
concentration results, multiscale selection and the reconstruction of finite
product lists from spatial scans. It applies the theory to weighted filters
and the order-20 schedule. The [research directory](matrix-multiplication/networks/)
includes the exact checks and the individual Metal and CUDA records.

The [continuous inverse at order three](matrix-multiplication/networks/order-three-inverse.md) derives the tetrahedron and its 25 products from a distance potential. In the unrestricted model the [coarse logarithmic limit](matrix-multiplication/networks/order-three-resolution.md) identifies two antipodal packets and the third-order fluctuation they must carry. A separate [finite dictionary inverse](matrix-multiplication/networks/order-three-dictionary.md) certifies recovery of all 23 published triples after their pairings and signs are erased.

### A stronger uniform arithmetic guarantee

The [weighted grid certificate](matrix-multiplication/networks/weighted-bound.json)
improves the original 24.17% saving to **24.73%** against standard
Strassen trees at every integer order from 8,192. The
[checker](matrix-multiplication/networks/weighted_bound.py) tries
weighted cores of side $2t^2b$ with $20 \le t \le 48$ and
$4 \le b \le 16$. The weight parameter is five for even $t$ and
four for odd $t$. For an order inside the finite interval
8,192–32,764 it considers eight nearby core sizes and pays for padding
or the remaining boxes. If the rounded-up half has already been
evaluated, one standard Strassen step with seven such children is
also eligible. The selected plans use this split at 12,564 of the
24,573 orders.

| Comparator additions per split | Limiting order in the finite interval | Uniform arithmetic saving |
| --- | ---: | ---: |
| Standard, 18 | 11,916 | 24.73% |
| Winograd, 15 | 8,239 | 21.09% |
| Discounted, 12 | 11,916 | 16.93% |

The upper bound comes from the same plans for all three comparisons.
A separate shifted cost check pays for rounding and the printed
rank-48 step beyond the finite interval.

### Composing the arithmetic bounds

At full order 40,960 we can use the [rank-48 formula](matrix-multiplication/check_printed.py)
with 48 [weighted inner circuits](matrix-multiplication/networks/heavy.py)
of order 10,240. Including 410 additions of blocks of that order gives
24,307,414,446,800 operations. The reference lower bound is
34,593,151,672,900. This proves an order-specific saving of at least
**29.73%** in arithmetic. The weighted guarantee over all orders
from 8,192 is 24.73%.

The [cost table](matrix-multiplication/networks/hexagon-bounds.csv)
also composes ten-block packings with inner six-coordinate circuits.
Each permissible path in the control uses its own standard Strassen
tree. Both methods pay for merging contributions at each output.
Replacing eight products by seven adds 14 block additions. At tile
width 2,048, with tridiagonal left input, the guaranteed savings are
30.16%, 28.32% and 28.13% for dense, upper and tridiagonal right
factors. Applying the uniform bound inside all blocks of width at
least 8,192 gives 31.42%, 29.59% and 29.41% respectively. The timed
programs use library leaves. The [arithmetic checker](matrix-multiplication/networks/hexagon_bounds.py)
rounds down to hundredths of a percentage point.

### Isolating the benefit of the recovered circuit

The [block comparison](matrix-multiplication/networks/block-comparison.csv)
uses four tile widths (64, 128, 512 and 1,024), five shapes and seeds
29511 and 29513 on each of two devices. Each shape and width has 16
paired rounds per device. A clock includes the signed input forms, batch
products and full output recovery. Across the 40 cases per device, the
four-method design gives 640 rounds and 2,560 measured products.

For the tridiagonal times upper triangular example at outer order three,
the direct library call performs dense multiplication. A second control
packs only the 14 paths allowed by the masks. It separates the saving
from sparsity from the extra saving of encoding eight paths as seven
signed products. Dense Strassen uses a single level in this test.

| Device, tile width 1,024 | Method | GPU median | Wall median | Max. relative Frobenius error |
| --- | --- | ---: | ---: | ---: |
| M5 | 13 products | 14.256 ms | 14.721 ms | 9.48 × 10⁻⁷ |
| M5 | 14 paths | 14.846 ms | 15.250 ms | 5.74 × 10⁻⁷ |
| M5 | One dense Strassen level | 24.748 ms | 25.110 ms | 1.52 × 10⁻⁶ |
| M5 | Direct MPS | 23.249 ms | 23.606 ms | 8.10 × 10⁻⁷ |
| RTX A6000 | 13 products | 1.893 ms | 1.913 ms | 9.48 × 10⁻⁷ |
| RTX A6000 | 14 paths | 1.945 ms | 1.983 ms | 5.74 × 10⁻⁷ |
| RTX A6000 | One dense Strassen level | 3.062 ms | 3.084 ms | 1.52 × 10⁻⁶ |
| RTX A6000 | Direct cuBLAS | 2.421 ms | 2.442 ms | 6.32 × 10⁻⁷ |

The paired savings against the 14 paths at width 1,024 were **2.61% on
the M5 and 3.41% on the RTX A6000**. At width 512 they were 6.57% and
−4.95%. In the order-four upper triangular case at width 1,024, the
reduction from 25 paths to 24 products saved 4.20% and 1.49% against
the respective path controls. Savings of 55.32% against MPS and 40.53%
against cuBLAS include the benefit of exploiting the masks.

In the dense order-three tests both decompositions lost to the direct
library call by paired GPU medians at every measured width on both
devices. The comparisons use matching seeds across devices. The two
[FP32 streams](matrix-multiplication/networks/block-streams.json) had
35 and 53 single-step differences in 33,554,432 samples per seed.
The comparisons pair calls on the same device and input.

[Small M5 tiles](matrix-multiplication/networks/structured-m5.json) ·
[Large M5 tiles](matrix-multiplication/networks/structured-m5-large.json) ·
[RTX A6000](matrix-multiplication/networks/structured-a6000.json) ·
[Check the table](matrix-multiplication/networks/check_blocks.py)

### Fresh inputs for the 13-product circuit

After the width sweep we fixed outer order three, an upper triangular
right operand and tile width 1,024. The follow-up used seeds 29601,
29602 and 29603 with eight rounds per pair. The
[confirmation checker](matrix-multiplication/networks/confirm_thirteen.py)
reports the results separately from the initial 16 rounds on each device.

| Device | GPU saved vs 14 paths by seed | Median GPU saved | GPU wins | Median wall saved | Wall wins |
| --- | --- | ---: | ---: | ---: | ---: |
| [M5](matrix-multiplication/networks/thirteen-m5.json) | 2.17%, 1.53%, 1.12% | 1.99% | 17/24 | 2.58% | 15/24 |
| [RTX A6000](matrix-multiplication/networks/thirteen-a6000.json) | 3.39%, 3.51%, 3.40% | 3.46% | 22/24 | 3.42% | 22/24 |

The M5 medians taken separately are 14.431 ms for the circuit and
14.395 ms for the paths. Pairing the observations gives a median time
saving of 0.277 ms. Wall savings against paths on the M5 varied from
−0.16% to 5.34% across seeds. Both devices favored the circuit over
the dense controls in all 24 GPU rounds.

### Holding the product count fixed

For $N$ allowed paths and $m$ path-disjoint cubes, seven-product substitutions
leave $N-m$ products. With $D$ occupied output blocks, signed Strassen uses
$N-D+14m$ block additions when each input and output form is evaluated
separately. The [mask checker](matrix-multiplication/networks/mask_tradeoffs.py)
compares the packing formulas with a dynamic program. With a tridiagonal left mask and nested
right neighborhoods in nonincreasing order, the maximum is the sum
of the even rows’ widths divided by two and rounded down individually. The [counts](matrix-multiplication/networks/mask-tradeoffs.csv)
also cover the case with two tridiagonal factors.

The squared coefficient cost $\Phi$ is $N+24m$ for the signed rule.
Using an equilateral triangle for every selected cube gives $N+128m/9$,
the minimum for these independent seven-product substitutions. The
[exact expansion](matrix-multiplication/networks/triangle.py) checks
$\Phi=254/9$ for the 13-product example, compared with 38 for signed
Strassen. This coefficient model concerns independent product noise.

The [M5](matrix-multiplication/networks/triangle-m5.json) and
[A6000](matrix-multiplication/networks/triangle-a6000.json) comparisons
reused both original pairs at order 3,072 with the same masks. The
equilateral circuit reduced measured relative error by 13.57% and
13.65% against the signed circuit on both platforms. Its paired GPU
overhead was 4.22% on the M5 and 4.80% on the A6000. The 14-path
control still gave smaller errors and the triangle took 0.05% and
1.47% longer, respectively, by paired GPU medians.

### Two tridiagonal factors

The [Metal](matrix-multiplication/networks/band-m5.json) and
[CUDA](matrix-multiplication/networks/band-a6000.json) extensions use
two seeds, eight rounds each, and tile width 1,024. The right operand
is now block tridiagonal too. The same path and dense controls isolate
the savings from the seven-product substitutions and from using the masks.

| Device | Order | Products vs paths | GPU ms vs paths | GPU saved vs paths | Wall saved vs paths | GPU saved vs direct library |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M5 | 4,096 | 24 vs 26 | 38.606 vs 40.472 | 3.49% | −0.48% | 54.42% |
| A6000 | 4,096 | 24 vs 26 | 3.579 vs 3.596 | 0.60% | 0.66% | 38.90% |
| M5 | 6,144 | 41 vs 44 | 59.182 vs 60.155 | 2.91% | 3.48% | 77.52% |
| A6000 | 6,144 | 41 vs 44 | 6.219 vs 6.236 | 0.84% | 0.52% | 66.94% |

The M5 GPU saving at 4,096 disappeared on the wall clock. At 6,144 the
packed method beat paths on both clocks in 15 of 16 rounds on the M5
and 10 of 16 on the A6000. The largest relative errors at 6,144 were
9.33 × 10⁻⁷ for the packed circuit and 5.74 × 10⁻⁷ for the path batch
on each device. The [offline check](matrix-multiplication/networks/band_cuda.py)
summarizes both devices and the two dense controls.

### Original dense CUDA comparison and replay

The [original CUDA tests](matrix-multiplication/cuda-trials.md) port the
order-20 D2 schedule and three-level two-strip Strassen (HS2) to row-major
FP32 maps and batched cuBLAS with TF32 disabled. At 10,240 D2 saved
about 17 ms in multiplication and spent about 23 ms extra on the maps
in a separate stage profile. The full Gaussian trials confirm the loss
against HS2 in all 36 rounds. At 20,480, 30,720 and 40,960 D2 finished
ahead of HS2 and direct cuBLAS in all 30 rounds on both clocks. At 40,960
the largest common buffer pool took about 31 GiB and D2 saved 19.47%
over HS2 and 35.05% over direct cuBLAS. Each larger size used one
input pair per card. The largest size ran on one card.

The [new CUDA replay](matrix-multiplication/networks/cuda-replay/) uses
seed 20261227 with the original plans. The [interactive timings](matrix-multiplication/networks/cuda-crossover.html)
keep its six rounds at each tested order separate from the original sweep.
At 10,240 D2 took 7.02% longer than HS2 and 4.39% longer than cuBLAS.
At 20,480 it saved 9.81% and 23.29%, respectively. On the [new 40,960
pair](matrix-multiplication/networks/cuda-replay/n40960-20261227.json)
GPU medians were 4.009 s for D2, 4.974 s for HS2 and 6.159 s for cuBLAS.
D2 saved **19.32% against HS2 and 34.88% against cuBLAS**, winning all
six rounds against both controls. Its largest relative Frobenius error
was 4.92 × 10⁻⁵, compared with 1.03 × 10⁻⁵ for HS2 and 2.56 × 10⁻⁶ for cuBLAS.

The [accuracy study](matrix-multiplication/networks/results/) uses its own
38 records. At 20,480 the fused change of means reduced the median relative
Frobenius error from 3.484 × 10⁻⁵ to 2.324 × 10⁻⁵ across three centered
Gaussian input pairs. It added 3.66% to D2’s GPU time, leaving 6.69%
saved over HS2. Apply an illustrative relative error limit of 3 × 10⁻⁵
after the experiment. The fused change was the fastest eligible method
in each of 15 rounds on both clocks. D2 alone missed that limit, while
HS2 and cuBLAS achieved smaller errors. The
[accuracy explorer](matrix-multiplication/networks/cuda-accuracy.html)
lets the reader vary that limit. The shifted and opposed-scale
inputs in that study test where the centered error model breaks down.

## A one-pass schedule at 10,240

[Raw confirmation runs](matrix-multiplication/confirmation-trials/)

Which sums should a matrix multiplication program store, and which
should it compute again? We tried both strategies on an Apple M5.
For dense 10,240 × 10,240 FP32 matrices, storing only 127 of 487
shared blocks per input made it possible to finish the product in
one pass with less than 2 GiB of shared buffers.

**On three fresh input pairs, D2 beat tuned two-strip Strassen in
23 of 24 rounds.** We fixed the kernels before generating those inputs.
The median paired savings were **10.83% in GPU time and 10.59% in wall
time**. D2 had higher error. Both methods passed the full FP64 check.

| Method | GPU median | Wall median | Largest relative Frobenius error |
|---|---:|---:|---:|
| D2, direct cyclic LITA | 962.51 ms | 964.67 ms | 3.53 × 10⁻⁵ |
| HS2, two-strip Strassen | 1,079.12 ms | 1,083.02 ms | 7.29 × 10⁻⁶ |

The percentages use within-round ratios. The table shows separate
medians. Memory pressure rose during two of the three trials. The
[per-input results](matrix-multiplication/confirmation-trials/summary.csv)
describe this device, order and implementation. At 1,280 Strassen
won the small check.

### Adding direct MPS on the same input pairs

The [three-way replay](matrix-multiplication/networks/live-m5.json)
retains the same D2 and HS2 kernels and 1,993.25 MiB buffer pool.
It runs all six permutations of D2, HS2 and MPS for each of the three
original inputs. D2 finished ahead of MPS in 18 of 18 rounds, with
paired savings of **40.15% GPU and 40.08% wall time**. HS2 and D2 each
won nine GPU rounds against each other. D2 saved 0.64% by paired GPU
ratios and 0.62% by wall ratios. The GPU savings by seed were −1.70%,
4.84% and 6.44% against HS2. Times rose across seeds in execution order,
so this experiment cannot distinguish input variation from changes
during the session.

| Method | GPU median | Wall median | Largest relative Frobenius error |
| --- | ---: | ---: | ---: |
| D2 | 700.74 ms | 704.96 ms | 3.53 × 10⁻⁵ |
| HS2 | 777.62 ms | 780.92 ms | 7.29 × 10⁻⁶ |
| MPS | 1,198.90 ms | 1,204.56 ms | 1.81 × 10⁻⁶ |

The [M5 protocol](matrix-multiplication/networks/structured-metal.md)
defines the clocks and full-output validation for each experiment.

The repository also studies arithmetic counts for arbitrary orders,
[uniform savings](#what-can-be-proved-without-an-upper-cutoff) and
[the cost of reducing both products and additions](#when-both-counts-must-fall).
The six-torsor construction below is a separate mathematical result.

## Why six torsors?

For the eight terms of a classical two-by-two block product, the
[partition count](matrix-multiplication/omission-minimum.md) drops from
at least 26 triples on five labels to **10 on six paired labels**.
Eight are diagonal. The two mixed terms cancel. Requiring distinct
omission pairs covered by two labels in each slot raises the minimum
to **16**, attained by the cycle. The cover lets each slot use two
partial sums. These bounds apply to the omission model before cancellation.

### When more labels help

Seven labels suffice to remove all mixed terms. Eight are necessary
if each slot must also have a two-label cover. The [nine-label
construction](matrix-multiplication/beyond-six.md) takes a different
route and evaluates all 27 terms of a three-by-three block product.
It saves at least **1% of arithmetic at every power of two from 262,144**
against the discounted full six-label cycle of Section 11.4 in the technical reference. The
guarantee rises to **14% from 16,777,216**. At 4,096 the six-label
cycle remains cheaper among these schedules. The large-order comparison
counts operations. The [GPU runs](matrix-multiplication/nine-trials/summary.csv)
cover orders 192 through 3072. At 3072 nine took 10.02 times as long
as six. The [stage timings](matrix-multiplication/nine-profile/) put
most of the nine-label time in the input and output sums.

## What survives at practical orders?

### One pass at 10,240

**D2 beat standard Strassen RS2 in 23 of 24 rounds** on one Apple M5,
saving 9.37% in paired GPU time and 8.40% in wall time. The three
Gaussian inputs gave GPU savings of 10.67%, 9.00% and 8.61%. The full
resident FP32 products used a shared pool of 1,975 MiB. D2 saved
24.93% of arithmetic but had higher maximum relative Frobenius error,
3.53 × 10⁻⁵ versus 7.29 × 10⁻⁶. RS2 won the small 1,280 check.

With [two wider Strassen strips and both sides tuned](matrix-multiplication/direct-trials.md#giving-both-methods-a-choice-of-unroll-settings),
D2 won 23 of 24 rounds, saving **8.81% GPU time and 7.50% wall time**.
Each side chose its unroll setting on the other two input pairs. Memory
pressure rose during the first of these three trials.

D2 stores 127 of the 487 shared values on each input and reconstructs
the other 360 from local expressions in each batch. The direct schedule
reduces map reads and writes by 35.85% compared with quadrants. All
7,980 packed expressions match the full-layout order-20 LITA kernel.

[Design and validation](matrix-multiplication/direct-trials.md) ·
[Source](matrix-multiplication/direct_cyclic.py) ·
[Paired comparisons](matrix-multiplication/direct-trials/summary.csv)

### Streaming the order-20 LITA product at 10,240

With a 2,015.5 MiB shared buffer pool on the M5, the quadrant schedule
Q2 saved **24.74% of arithmetic** against standard Strassen RS2 but
took **5.07% longer** on the GPU and **6.06% longer** on the wall clock
by median paired ratios. Q2 won 6 of 24 GPU rounds. GPU medians were
1,140.08 ms and 1,089.42 ms respectively. The paired GPU deficit was
5.42%, 4.73% and 4.64% on the three Gaussian inputs. VM pressure rose
during the second and third trials.

Q2 walks the four output quadrants clockwise inside each block. It
retains the packed left input across horizontal moves and the right
input across the vertical move. Both suffix maps run on half a block
four times. Compared with four row strips this lowers the scheduled
map traffic from 10,908,336,128 to 9,398,255,616 FP32 words. Both
schedules produced byte-identical cyclic outputs on all three inputs
and on the 1,280 integer check. The largest Q2 relative Frobenius
error was 3.53 × 10⁻⁵ against FP64, versus 7.29 × 10⁻⁶ for RS2.
The [row-strip trial](matrix-multiplication/strip-trials/summary.csv)
had a 9.74% paired deficit in a separate session with eight methods.
The two sessions do not isolate a direct speedup.

[Quadrant source](matrix-multiplication/quadrant_cyclic.py) ·
[Paired results](matrix-multiplication/quadrant-trials/summary.csv) ·
[Record audit](matrix-multiplication/check_quadrant_trials.py)

### Selecting on other inputs

Which result survives if neither side can choose its kernel on the
input used for scoring? We selected both methods on two input pairs
and measured their recorded times on the third, rotating through
all three. Each row uses only the methods tested together on the M5.

| Order and experiment | Cyclic vs standard Strassen | Cyclic vs all other methods | Cyclic or balanced vs standard Strassen |
|---|---:|---:|---:|
| 4,096 fragment | −14.76% | −13.82% | 2.10% |
| 6,144 fragment | −5.48% | −8.08% | 1.48% |
| 8,192 fragment | 0.16% | −0.90% | 5.19% |
| 8,192 basis | 1.86% | −0.37% | 1.86% |
| 9,216 wide | 3.58% | 1.96% | 3.58% |
| 10,240 wide | **7.56%** | **4.85%** | **7.56%** |

These are median paired GPU savings. The balanced rank-48 tensor
was the better choice in the smaller fragment experiments. At 8,192
the choice changed between sessions. The wider cyclic schedules
won at both larger orders. This retrospective check reuses the
same three inputs per row, including the elevated memory pressure
in the 10,240 experiment. The measured differences depend on the
device, method set and order.

[Selection rules and results](matrix-multiplication/basis-trials.md#holding-out-an-entire-input-pair) ·
[All choices and both clocks](matrix-multiplication/held-input.csv)

### Tuning both sides at 8,192

The fastest cyclic program (C2) took **407.54 ms** on one Apple M5.
The fastest of three standard Strassen variants (RS2) took **420.55 ms**.
All eight implementations ran complete resident FP32 products with
the same register tile. The cyclic programs used 256-side final
products and the standard Strassen controls used 512.

| Candidate versus RS2 | Arithmetic saved | Paired GPU saved | Paired wall saved | GPU wins |
|---|---:|---:|---:|---:|
| C2, rescheduled maps | 18.07% | **2.93%** | 2.76% | 20/24 |
| CF, sums shared at input | **19.44%** | 2.66% | 1.93% | 15/24 |
| RG2, balanced rank-48 | 1.81% | 2.37% | 2.35% | 17/24 |

The times are separate medians. Savings pair calls in the same round.
C2 saved 4.95%, 3.24% and 0.96% of GPU time over RS2 by input.
Memory pressure rose during the first trial. All three passed the
FP64 check, with higher relative error for the cyclic methods.
Against RG2 the C2 gain was 1.25% in paired GPU time, with 13 wins.

CF moves two sums across the outer tensor maps. Its register
input formulas then need only three more additions per side, the
minimum for these seven forms. The new proof guarantees **10.36%
arithmetic savings from 10,240** against Strassen trees with
contracted leaf length at least 256, even granting their linear
maps for free. The guarantee reaches **24.27% from 327,680**.
Shorter stops change this comparison. The basis improved the
operation count but took 1.38% longer than C2 in the paired GPU test.

[Methods, data and reproduction](matrix-multiplication/basis-trials.md) ·
[Paired comparisons](matrix-multiplication/basis-trials/summary.csv) ·
[Paper, Section 15](manuscript/balanced-products.pdf) ·
[Proof checks](matrix-multiplication/basis-bounds.json)

### Holding the register leaf at 256

On the Apple M5 the wider cyclic schedules (WR) gave the fastest
median complete FP32 product among eight tested methods at both
orders. RS was the fastest standard Strassen control. The two methods
use the same 32 by 32 register microkernel. Their final matrix
product sizes differ.

| Order | WR GPU ms | RS GPU ms | WR ops saved | Paired GPU saved | Paired wall saved | GPU wins |
|---:|---:|---:|---:|---:|---:|---:|
| 9,216 | 576.56 | 597.28 | 21.98% | 3.58% | 3.09% | 14/24 |
| 10,240 | 747.30 | 814.08 | 25.03% | **7.56%** | 7.35% | 21/24 |

Each time is a separate median. Savings pair complete products in
the same rounds over three inputs. At 10,240 the paired GPU savings
against RS were 8.68%, 7.56% and 6.44% on those inputs. Against
the balanced rank-48 alternative RG the paired saving was 4.85%.
WR had higher numerical error than RS. Both passed the common
FP64 reference check. Memory pressure rose during all three
10,240 trials, so the timing needs confirmation with more headroom.

The [smaller buffer layout](matrix-multiplication/wide-trials.md#reusing-the-cut-storage)
cuts the shared pool by 303 MiB at 9,216 and 347 MiB at 10,240.
Replaying the first input at each order reproduced all eight warmup
digests per order. With normal memory pressure at every sample,
WR saved 7.57% and 7.36% of paired GPU time against RS at 9,216
and 10,240. These are separate one-input results.

We used cyclic groups of nine and ten labels to schedule a variant of
the LITA tensor. For these original input maps the proof gives **8.13% arithmetic savings
at every order from 10,240** against seven-product trees whose
classical stops have contracted length at least 256, even granting the
controls free intermediate linear maps. Smaller leaves change that
comparison. Six standard levels beat WR's arithmetic count at both
measured orders.

[Schedules, proof and reproduction](matrix-multiplication/wide-trials.md) ·
[Paper](manuscript/balanced-products.pdf) ·
[All paired results](matrix-multiplication/wide-trials/summary.csv) ·
[Arithmetic certificates](matrix-multiplication/retained-wide.json)

### Moving the input layout through the tensor

A new GPU implementation groups the 2,234 products of an order-16
LITA variant by shifts of two templates on seven labels. We proved
that the fragment permutation can be done once at the shared input
maps. This preserves every arithmetic operation and gave identical
output hashes. At 8,192 the move saved **5.73%** in paired GPU time
against the same calculation with per-batch permutations.

The table compares that implementation (Early) with optimized
register Strassen (RS) on one Apple M5. Both use the same FP32
register microkernel at different final leaf sizes. Each size has
18 paired rounds over three inputs. Times are separate medians.
Savings use within-round ratios. Negative savings indicate a loss.

| Order | Early GPU ms | RS GPU ms | Early ops saved | Paired GPU saved | Wins |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 73.96 | 63.51 | 17.56% | −16.13% | 0/18 |
| 6,144 | 194.05 | 184.11 | 17.90% | −5.07% | 2/18 |
| 8,192 | 407.02 | 412.38 | 18.07% | 2.11% | 10/18 |

Against three-level Strassen, Early saved **24.98% of arithmetic
and 5.23% of GPU time** at 8,192. The separate balanced tensor RG
was fastest in that session at 393.87 ms. RG and RS share both
leaf size and register kernel. RG's paired GPU savings over RS at
8,192 ranged from 0.92% to 5.19% across four experiments. The
current data support a small, size-dependent advantage.

[Proof, measures and reproduction](matrix-multiplication/plane-trials.md) ·
[Paper](manuscript/balanced-products.pdf) ·
[All paired layout comparisons](matrix-multiplication/fragment-trials/summary.csv)

### Giving both methods a final split in registers

**The advantage against the fastest Strassen control is small.**
On the Apple M5, a SIMD group now accumulates seven products per
16×16 region before recombining them. Both the balanced tensor RG
and standard Strassen RS get this optimization. The balanced tensor
uses the order-four, rank-48 formula. The six-torsor algorithm is
a separate construction.

| Order | RG GPU ms | RS GPU ms | Three-level Strassen ms | RG ops saved vs RS | Paired GPU time saved vs RS | Wins vs RS |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 74.51 | 74.27 | 73.31 | 1.57% | 1.59% | 15/24 |
| 6,144 | 231.63 | 235.93 | 241.61 | 1.73% | 2.07% | 16/24 |
| 8,192 | 530.94 | 536.76 | 558.82 | 1.81% | 1.23% | 14/24 |

Times are separate medians of complete FP32 products. The percentages
pair calls within each round, so the direction can differ at 4,096.
At 8,192 RG saved 3.35% in paired GPU time against three-level
Strassen and 1.23% against the faster RS. The fractional arithmetic
gain over RS tends to 1/49. A separate proof shows why relocating
origins in the three-label pairing cannot beat standard Strassen's
leaf count at any power-of-two tile count per side above one.

[Full comparison and three-label limit](matrix-multiplication/register-trials.md) ·
[Proof paper](manuscript/balanced-products.pdf) ·
[Raw trials](matrix-multiplication/register-trials/) ·
[Paired data](matrix-multiplication/register-trials/summary.csv)

### Earlier comparison with MPS leaves

**Three-level Strassen was fastest in this Apple M5 experiment.**
At 8,192 the paired version of the tensor took 10.56% longer than
three-level Strassen and 25.22% less time than direct MPS. Compared
with four-level Strassen at the same 512-side leaf size, it saved
0.30% in paired GPU time, with the direction varying between inputs.

| Real FP32 order | Paired tensor GPU ms | S4 GPU ms | S3 GPU ms | Direct MPS GPU ms |
|---:|---:|---:|---:|---:|
| 4,096 | 82.51 | 83.72 | **68.57** | 72.94 |
| 6,144 | 268.48 | 282.14 | **217.86** | 313.48 |
| 8,192 | 587.64 | 591.50 | **538.11** | 806.11 |

Each median covers 18 complete products. The time percentages use
within-round ratios. The paired version uses a restriction of the
six-label identity and Pan's two-product aggregation on three pairs
of Strassen products. Its arithmetic bill at 8,192 is 10.41% below
S3's and 2.15% above S4's.

In a separate 8,192 experiment, the hardware matrix instruction cut
the original six-torsor kernel's GPU time by **42.82%**. Giving
full-depth Strassen the same change cut its time by **49.34%**.
With both optimized, the cycle saved **19.34%** in paired GPU time,
winning all 12 rounds at the same 8×8 leaf size. Its modeled
arithmetic saving remained 24.87%.

[Matched trials, formulas and controls](matrix-multiplication/cycle-trials.md) ·
[All raw records](matrix-multiplication/cycle-trials/) ·
[Paired results](matrix-multiplication/cycle-trials/summary.csv)

### Earlier comparison with explicit shuffle leaves

**At 8,192, the six-torsor kernel used 24.87% fewer scalar operations
and took 27.95% less GPU time than full-depth Strassen with the same
8×8 Metal multiply.** It won all 12 rounds across three input pairs.
Three-level Strassen (S3) with 1,024-side MPS leaves was faster than
both. For this order the cycle took 6.03 times as long as S3 and 3.76
times as long as direct MPS in the paired comparisons.

| Order | Cycle GPU ms | Strassen to 8 GPU ms | S3 GPU ms | Direct MPS GPU ms | Operations saved vs Strassen to 8 | Paired GPU time saved vs Strassen to 8 |
|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 55.25 | 59.14 | 8.24 | 5.45 | 2.54% | 6.20% |
| 4,096 | 493.72 | 613.92 | 69.53 | 73.55 | 23.66% | 17.56% |
| 8,192 | 2,992.20 | 4,163.12 | 497.28 | 816.12 | **24.87%** | **27.95%** |

These are real FP32 products on the same Apple M5, including all
transforms. Times are medians. Percentages use paired ratios.
At 8,192 the pruned cycle costs 276,730,476,096 operations, saving
27.03%. The executed kernel costs 284,939,564,096 including extra
additions for padding and recomputation, against 379,244,081,472
for the matched Strassen control. The [four-way comparison](matrix-multiplication/cycle-gpu.md)
includes error checks, raw records and a reproducible count of the
generated schedules.

### Earlier comparison with larger leaves

At 8,192 the balanced G and S3 schedules with 1,024-side leaves
differ by 1.83% in represented operations. Their median paired GPU
saving in the six-method trial was 3.25%.

The [matched counts for eight orders](matrix-multiplication/six-way.md#operation-counts-for-these-exact-gpu-schedules)
include both timing clocks. The data do not identify a memory bottleneck.

**At real order 8,192 on an Apple M5, the balanced 336-product
kernel won 49 of 56 GPU pairs against three standard Strassen levels
across two experiments.** Median paired time savings were 2.32% on
the GPU and 2.23% from command creation to completion. Relative error
fell by about 29%. The result at 4,096 remains mixed.

This experiment compared six native FP32 methods on each of
16 input pairs. The first three timing columns are median GPU
milliseconds. The last two compare G with S3 within the same round.

| Order | Direct MPS | Strassen S3 | Balanced G | Paired GPU time saved | Wins |
|---:|---:|---:|---:|---:|---:|
| 3,072 | 24.51 | 27.15 | 25.76 | 1.96% | 17/24 |
| 4,096 | 72.32 | 66.98 | 67.54 | 2.06% | 17/24 |
| 4,608 | 130.25 | 108.13 | 105.43 | 1.92% | 15/24 |
| 5,120 | 169.25 | 137.96 | 135.81 | 1.12% | 17/24 |
| 6,144 | 317.64 | 234.84 | 233.00 | 1.06% | 16/24 |
| 6,656 | 400.09 | 284.84 | 278.77 | 2.78% | 21/24 |
| 7,168 | 489.33 | 344.72 | 334.08 | 3.01% | 22/24 |
| 8,192 | 800.19 | 538.88 | 512.78 | 3.25% | 22/24 |

The medians of within-round ratios can give a different ordering
from separate time medians, as at 4,096. The balanced kernel was
fastest by median GPU time at the six tested orders from 4,608 on.
The translated three-point outer digit QG gave about 41% lower
error than S3 at a time penalty. Direct MPS was the most accurate.

[Six-method timings and errors](matrix-multiplication/six-way.md) ·
[Raw results](matrix-multiplication/six-way/) ·
[Earlier four-method comparison](matrix-multiplication/balanced-strassen.md)

### What the proofs establish

The [paper](manuscript/balanced-products.pdf) and its
[standalone TeX source](manuscript/balanced-products.tex) give the
complete order-four circuit. The [integer checker](matrix-multiplication/check_printed.py)
expands the printed wires directly. The Lille tensor saves one product
per group of 49. Balancing its three bases minimizes the modeled
mean-square coefficient on its compatible basis orbit. The proof
identifies every minimizing basis and covers products of balanced
digits even with changes mixing their coordinates.

For every integer order from 4,096 a single balanced step over
optimally stopped children saves at least **1.62% of real arithmetic**
against the standard split, stop and pad family.

**For real matrices of every integer order from 8,192 on, the original
cycle construction with its rank-48 extension saves at least 24.17%
in arithmetic** against
the defined 18-addition standard Strassen family, allowing
rectangular tiling, padding and arbitrary stopping. The
[cycle verifier](matrix-multiplication/cycle_bound.py) covers 24,573
consecutive orders. The balanced order-four extension contracts a
shifted cost ratio by **48/49** per fourfold scale. Against Winograd
the uniform saving is 20.41%. The broader circuit collection gives
20.80% for complex data against standard Strassen. The
[new weighted certificate](#a-stronger-uniform-arithmetic-guarantee)
raises the real guarantees to 24.73% and 21.09%, respectively, against
standard Strassen and Winograd.
[Reference family and all-order proof](matrix-multiplication/strassen-bound.md)

### Earlier comparison with classical blocking

**Native GPU comparison on Apple M5.** A three-layer seven-product
split keeps large dense leaves on Apple's MPS engine. Median GPU
milliseconds for full real FP32 products, including all transforms,
were as follows. The saving uses the best tested classical grid.

| Order | Single MPS | Best classical grid | Transported split | Standard Strassen | Saved vs grid |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 106.15 | 103.40 | 94.48 | 99.98 | 8.63% |
| 6,144 | 413.52 | 398.57 | 333.29 | 334.43 | 16.38% |
| 8,192 | 1,214.34 | 951.47 | 786.25 | 778.07 | 17.36% |

The two seven-product versions split their eight rounds evenly at
8,192. Standard Strassen had lower error. For complex64 at 4,096,
two layers with three-point coordinates saved **15.87% and 10.59%**
on two inputs against the fastest direct three-real-product control.
At fixed depth the coordinates cut relative error by about 18% against
Gauss. The timing gain comes primarily from reducing the large products.

[Methods, accuracy, controls and timings](matrix-multiplication/vendor-check.md) ·
[All-order arithmetic bounds](matrix-multiplication/retained-tiles.md) ·
[Mean-square error proof](matrix-multiplication/product-errors.md#mean-square-error-at-any-depth)

### Comparison within the sparse LITA architecture

**Full Cartesian complex GEMM on Apple M5.** Against two levels of
the pinned LITA-32 formulas on the same Metal backend, the transformed
maps lowered median GPU time by **4.38% at 2,048, 8.25% at 3,072 and
6.54% at 4,096**. At 4,096 a separate run with exactly the same
variable product count as LITA saved **7.20%**. All methods passed
the complex128 accuracy check. These measurements compare fixed
tensor implementations with compensated arithmetic. In the separate
[vendor comparison](matrix-multiplication/vendor-check.md) that
transformed sparse implementation was much slower than direct MPS.

[Theory, timings and comparison scope](matrix-multiplication/stream-gemm.md) ·
[4,096 samples](matrix-multiplication/stream-4096.json) ·
[Equal-rank repeat](matrix-multiplication/stream-equal-4096.json)

### Minimizing products under an arithmetic budget

At **2,048, 4,096, 8,192 and 16,384**, both real and complex matrix
products can use **at least 11.5% fewer real variable products** while
keeping total arithmetic at least 1% below the recorded equal-price
minimum of the 179-step reference. Keeping the two input factors
separate still gives at least 11.3% fewer products under the same cap.

At complex order 4,096 this trades 18.88% more linear work for 28.67%
fewer products. If the objective is the **lowest total arithmetic**,
a different circuit saves 4.90% of total operations there. None of
these numbers measures elapsed time.

[Matched Metal kernels](matrix-multiplication/fused-sections.md) now
cover the delayed triangle sums and signed paths in the complex 4,096
plan. On Apple M5, fusing the input sums with their products reduced
median GPU time from **1.671 to 1.171 ms** for 32 triangle sections.
For the signed paths, the fastest kernels used ordinary products.
Both results concern encoded blocks. The full GEMM above uses plain
leaves and three streamed projections. Timing the exact mixed-product
plan remains open. [Section samples](matrix-multiplication/joint-kernels.json)

[Polynomial identity and proof](matrix-multiplication/polynomial-prices.md) ·
[All 60 product comparisons](matrix-multiplication/product-budget.tsv) ·
[90 reoptimized price comparisons](matrix-multiplication/polynomial-prices.tsv)

## When both counts must fall

**Every power of two from 4,096 onward saves at least 1% in both
linear operations and variable products. Every integer order from
6,540 through 16,384 saves at least 1.16% in each for real matrices
and 1.13% for complex matrices.** Allowing mixed real scalar gates
raises the complex guarantee to 1.28%. These arithmetic
bounds cover arbitrary dense real and Cartesian complex matrices,
including every tie for the least total operation count in the
[179-step reference](matrix-multiplication/double-lift.md#what-is-compared).
The reference includes 28 LITA bases, binary axes, path sharing,
conversion and optimized borders.

The [proof](matrix-multiplication/retained-orders.md) uses a common
change of coordinates to simplify the tensor maps. It evaluates the
first part of an inner map before the outer map expands into thousands
of terms. Even subproblems using different numbers of binary steps
can share this work. Spending some of the saved linear operations
on another binary step in selected groups reduces the product count.
The [exact counts](matrix-multiplication/retained-orders.tsv) include
the cost of recomputing sums and handling odd sizes.

The [whole-row construction](matrix-multiplication/retained-orders.md#changing-depth-before-the-second-map-finishes)
combines a pinned first origin with a free second origin. It applies a
binary change before the second map finishes. For complex order 13,208,
including its eight-wide rim, the explicit circuit saves 0.9651% in both
counts before the additional reconstruction step. The stronger interval
bound uses [delayed path and triangle sums](matrix-multiplication/polynomial-prices.md#reconstruct-mixed-triangles-after-the-second-map).

| Order | Real saving in each count at least | Complex saving in each count at least |
|---:|---:|---:|
| 12,288 | 2.2813% | 1.8419% |
| 16,384 | 2.3499% | 1.7448% |
| 24,576 | 1.7102% | 1.2300% |
| 32,768 | 1.6118% | 1.1287% |
| 49,152 | 1.1328% | 0.8116% |
| 58,848 | 0.5977% | 0.4222% |
| 65,536 | 1.0308% | 2.1501% |

For complex 65,536 the table uses the stronger
[24-row grid](matrix-multiplication/retained-orders.md#the-grids-and-powers-of-two).
The other rows use the two nested maps. The smaller of the two
percentage savings is rounded down. GPU throughput remains unmeasured.

### Earlier selection against one recorded minimizer

**At every integer order from 256 to 16,384 the selected circuit saves
at least 0.07% in both linear work and variable products. From 6,540
through 16,384 the minimum guaranteed by the table is 0.38% in both.**
The [proof and recipes](matrix-multiplication/selected-pairs.md) and
[32,258 comparisons](matrix-multiplication/selected-pairs.tsv) cover
arbitrary dense real and Cartesian complex matrices. Each comparison
uses the recorded equal-price minimizer of the
[179-step reference](matrix-multiplication/double-lift.md#what-is-compared)
including 28 LITA bases, recursive paths, coordinate conversion and borders.

A [common change of coordinates](matrix-multiplication/shear-potential.md)
zeros an entire family of border entries. This lowers the cost of the
linear maps. Spending part of that saving to deepen selected four-term
paths lowers the number of products too. At some larger orders the
[six-label cycle](matrix-multiplication/cycle-eight.md) wins instead.

Within each field the same circuit gives both columns. Linear work counts
real additions, subtractions and fixed nonunit scales. Signs and copies
are free. These are arithmetic bounds. GPU throughput remains unmeasured.

| Order | Real linear work saved | Real products saved | Complex linear work saved | Complex products saved |
|---:|---:|---:|---:|---:|
| 256 | 1.7605% | 1.7630% | 1.2815% | 1.2835% |
| 512 | 1.1406% | 1.1425% | 0.7971% | 0.8004% |
| 1,024 | 0.6976% | 0.6982% | 0.4713% | 0.4725% |
| 1,536 | 0.4060% | 0.4055% | 0.2648% | 0.2645% |
| 2,048 | 0.4059% | 0.4055% | 0.2648% | 0.2645% |
| 3,072 | 3.1867% | 6.0985% | 3.5989% | 6.0985% |
| 3,687 | 0.1115% | 0.1111% | 0.0705% | 0.0705% |
| 4,001 | 6.2520% | 8.3857% | 6.5195% | 8.3767% |
| 4,096 | 3.7044% | 6.0985% | 4.0477% | 6.0985% |
| 4,648 | 0.0902% | 0.0897% | 1.2431% | 1.2431% |
| 6,144 | 4.2351% | 9.7504% | 1.0633% | 1.0633% |
| 7,168 | 3.5864% | 3.5864% | 1.0506% | 1.0506% |
| 8,192 | 4.0419% | 4.0419% | 1.0418% | 1.0418% |
| 11,008 | 0.9748% | 0.9748% | 0.8909% | 0.8909% |
| 12,288 | 0.9258% | 0.9258% | 0.7250% | 0.7250% |
| 16,384 | 0.9070% | 0.9070% | 0.6250% | 0.6250% |

The smallest simultaneous savings occur at real 4,648 and complex
3,687. Across the full interval the median of the smaller reduction
is 0.8510% real and 0.6235% complex. The improvement at 4,096 uses
the earlier cycle. At real 1,024 the new circuit more than doubles
the previous 0.332% simultaneous saving.

[Check the signed maps](matrix-multiplication/check_pairs.py) · [Reproduce all prices](matrix-multiplication/select_pairs.py)

## What can be proved without an upper cutoff?

The [retained bounds](matrix-multiplication/retained-orders.md)
hold simultaneously for linear operations and variable products,
against any equal-price minimizing plan in either field.

| All integer orders starting at | Guaranteed reduction in each count |
|---:|---:|
| 256 | 0.089% real, 0.075% complex |
| 4,800 | 0.1175% |
| 6,540 | 0.40% |
| 150,000 | 1.00% |

Strict savings at every positive order are impossible. At real order
one the reference has one variable product and zero linear gates.

**From order 228 real and 20 complex, one replacement saves at least 0.01% of
the linear operations and at least 0.01% of the variable products.**
This covers every integer order from those thresholds, with no upper cutoff.
For real orders 71 through 227 the guarantee is 0.001% in each count.
The [smaller-order check](matrix-multiplication/joint-percentage.md#smaller-orders-and-the-placement-of-complex-conversion)
also covers real 64 and complex 16.
Compare against any equal-price minimizer of the
[179-step reference](matrix-multiplication/double-lift.md#what-is-compared),
which includes 28 LITA bases, path sharing, both complex coordinate
choices and optimized borders. The replacement can depend on the chosen
reference plan. It retains the stated percentage when the relative
price of linear work and products changes with those circuits fixed.

The [order-four lower bound](matrix-multiplication/binary-grid-barrier.md)
explains a smaller unresolved case. At real 68 a change of matrix index
bases alone cannot reduce the linear cost of the two binary steps with
the same 49 classical children. The bound allows mixed intermediates.

The [proof](matrix-multiplication/joint-percentage.md) uses the linear
work saved by the tensor maps to fund seven-product replacements in
selected classical subproblems. It checks every core through 500,000
including tied choices. From 500,000 upward, the [torsor grid
construction](matrix-multiplication/joint-grid.tsv) gives **at least 1%
in each count against every reference plan**. A separate
[additive guarantee](matrix-multiplication/joint-bound.md) can be
stronger at smaller orders.

### Earlier comparison minimizing total work and products together

The following comparison allows linear operations to increase when
the reduction in variable products covers their cost. Each total
includes its products exactly once.

These offers include circuits obtained by [taking an extra binary step
on selected paths](matrix-multiplication/path-depth.md) or [using cyclic
torsor grids](matrix-multiplication/lane-grid.md). Both savings below
compare the same pair of circuits. The reference minimizes total
operations over its stated menu, so its product column is the product
count of that plan. The comparison permits different subproblems to
use different formulas in the replacement.

| Field and order | Control total | New total | Total saved | Control products | New products | Products saved |
|---|---:|---:|---:|---:|---:|---:|
| Real 256 | 20,320,640 | 20,094,144 | 1.115% | 7,260,160 | 7,078,912 | 2.496% |
| Real 512 | 132,794,816 | 131,736,192 | 0.797% | 50,821,120 | 49,552,384 | 2.496% |
| Real 1,024 | 891,175,232 | 885,872,256 | 0.595% | 355,747,840 | 346,866,688 | 2.496% |
| Real 2,048 | 6,082,313,408 | 5,900,862,544 | 2.983% | 2,490,234,880 | 2,046,071,104 | 17.836% |
| Real 3,072 | 18,690,345,972 | 17,880,600,708 | 4.332% | 7,353,974,880 | 6,905,489,976 | 6.099% |
| Real 4,001 | 39,466,844,176 | 36,681,675,576 | 7.057% | 14,890,393,751 | 13,641,732,626 | 8.386% |
| Real 4,096 | 41,943,103,808 | 39,972,019,008 | 4.699% | 17,431,644,160 | 16,368,568,832 | 6.099% |
| Complex 256 | 58,336,320 | 57,832,448 | 0.864% | 21,780,480 | 21,236,736 | 2.496% |
| Complex 512 | 387,685,440 | 385,212,032 | 0.638% | 152,463,360 | 148,657,152 | 2.496% |
| Complex 1,024 | 2,629,943,232 | 2,616,844,160 | 0.498% | 1,067,243,520 | 1,040,600,064 | 2.496% |
| Complex 2,048 | 18,069,464,640 | 17,466,169,360 | 3.339% | 7,470,704,640 | 6,138,213,312 | 17.836% |
| Complex 3,072 | 55,664,639,964 | 53,109,861,012 | 4.590% | 22,061,924,640 | 20,716,469,928 | 6.099% |
| Complex 4,001 | 117,536,334,131 | 109,043,072,781 | 7.226% | 44,719,193,254 | 40,973,209,879 | 8.377% |
| Complex 4,096 | 125,106,826,176 | 118,970,383,936 | 4.905% | 52,294,932,480 | 49,105,706,496 | 6.099% |

Across [every order from 256 through 4,096](matrix-multiplication/joint-savings.tsv),
the smaller of the two savings has median **0.586% real and 0.486% complex**.
It falls to **0.0569% at real 3,691** and **0.0390% at complex 3,682**.
These are operation counts for exact dense multiplication. GPU execution
time and data movement are unmeasured.

**Separating products from linear work matters.** At real order 1,024
the table's circuit uses 3,578,176 more linear operations. The
[new selection](matrix-multiplication/selected-pairs.md#why-the-algebra-helps)
saves 3,735,392 linear operations and 2,483,712 products at that order.
It lowers both counts throughout its range, so any nonnegative
relative prices preserve its advantage over the fixed reference. At
real 4,096 both selections use the same circuit, saving 3.704% of
linear work and 6.099% of products.

[How to reproduce the counts](matrix-multiplication/joint-savings.md) · [Finite verification](matrix-multiplication/joint_bridge.py) · [Unbounded verification](matrix-multiplication/joint_grid.py) · [Order checker](matrix-multiplication/joint_savings.py)

## How much arithmetic can we save at the same product count?

**For every integer order from 256 through 4,096, keeping the control’s chosen recursion and product count saves at least $2n^2$ real operations on real matrices and $4n^2$ on complex matrices.** The [matched comparison](matrix-multiplication/sheared-orders.md) checks every size, including odd sizes. Its median saving is 0.1720% real and 0.1237% complex. The improvement is small at many orders.

The [reference](matrix-multiplication/double-lift.md#what-is-compared) minimizes a specified arithmetic bill over 179 square steps, including 28 LITA bases, binary levels, shared paths, rectangular products, classical stopping, complex coordinate choices and a tiled border. Each real addition, subtraction, fixed nonunit scale and variable product costs one. Signs and copies are free. Conversion, padding and assembly are charged. These counts establish no GPU timing result or global minimum rank.

The main change is a [common basis shear](matrix-multiplication/edge-shift.md) in all three slots of the trace tensor. Adjacent changes cancel. [Pinning the origin after the shear](matrix-multiplication/fixed-origin.md) keeps six terms zero. At base 32 it brings the linear work from 104,810 to 101,930 operations and preserves all 14,180 products and 717 shared paths.

### Earlier comparison isolating the map changes and incomplete blocks

This comparison excludes the new two-depth and lane choices above. The first two cost columns below have **exactly the same variable products**. The last two counts allow a different plan. The saving compares its total with the control total. For example at real order 1,024, changing the maps saves 2,949,120 operations. Reoptimizing saves 3,783,104 operations while spending 150,528 more products. At order 3,920 the new plan reduces both counts.

| Field and order | Control total | Same tree total | Products in both | New plan total | New plan products | Saving |
|---|---:|---:|---:|---:|---:|---:|
| Real 256 | 20,320,640 | 20,136,320 | 7,260,160 | 20,070,336 | 7,263,232 | 1.2318% |
| Real 512 | 132,794,816 | 132,057,536 | 50,821,120 | 131,813,760 | 50,842,624 | 0.7388% |
| Real 1,024 | 891,175,232 | 888,226,112 | 355,747,840 | 887,392,128 | 355,898,368 | 0.4245% |
| Real 1,312 | 1,833,834,497 | 1,828,785,409 | 774,410,406 | 1,790,981,635 | 678,034,056 | 2.3368% |
| Real 2,048 | 6,082,313,408 | 6,070,516,928 | 2,490,234,880 | 5,900,862,544 | 2,046,071,104 | 2.9833% |
| Real 3,920 | 39,108,358,107 | 39,067,603,419 | 17,213,068,782 | 37,468,763,802 | 14,978,555,550 | 4.1924% |
| Real 4,096 | 41,943,103,808 | 41,895,917,888 | 17,431,644,160 | 39,972,019,008 | 16,368,568,832 | 4.6994% |
| Complex 256 | 58,336,320 | 57,967,680 | 21,780,480 | 57,842,432 | 21,789,696 | 0.8466% |
| Complex 512 | 387,685,440 | 386,210,880 | 152,463,360 | 385,770,368 | 152,527,872 | 0.4940% |
| Complex 1,024 | 2,629,943,232 | 2,624,044,992 | 1,067,243,520 | 2,622,706,304 | 1,067,695,104 | 0.2752% |
| Complex 1,960 | 16,852,862,055 | 16,832,484,711 | 7,377,029,478 | 16,148,104,896 | 6,419,380,950 | 4.1818% |
| Complex 2,048 | 18,069,464,640 | 18,045,871,680 | 7,470,704,640 | 17,466,169,360 | 6,138,213,312 | 3.3388% |
| Complex 4,096 | 125,106,826,176 | 125,012,454,336 | 52,294,932,480 | 118,970,383,936 | 49,105,706,496 | 4.9050% |

The new plan at 2,048 and 4,096 uses the [earlier cyclic grid at equal prices](matrix-multiplication/price-intervals.tsv). Other rows use the [new order-by-order comparison](matrix-multiplication/sheared-orders.tsv), which isolates the map changes and the [incomplete inner blocks](matrix-multiplication/sheared-orders.md#moving-the-inverse-face-corrections-through-a-base). That comparison alone saves at least 1% at 625 real and 624 complex orders among the 3,841 orders from 256 through 4,096.

### Guarantees with no upper cutoff

* **At the same or fewer products**, let $w=1$ real or $2$ complex. Every repeated-child control plan has a replacement saving at least $49wn^2/32$ operations from real order 230 and complex order 134. The [induction](matrix-multiplication/pinned-prices.md) also covers a reference that reoptimizes at any finite product price at least as high as the positive price of a linear operation.
* **At equal prices**, allowing either the new circuits or the previous grids and exchange gives at least **0.1% from real order 194 and 0.0829% from complex order 12**. At every power of two from 2,048 both fields save at least 2%. The [proof](matrix-multiplication/sheared-orders.md#equal-price-results) combines a finite exact check with the existing large-order result. These percentages allow the number of products to change.
* The [smaller-order guarantee](matrix-multiplication/finite-prices.md) of $49n^2/2048$ operations at the same or fewer products starts at real 46 and complex 12. When a product costs two additions, a [separate argument](matrix-multiplication/small-premiums.md) proves strict savings from real 30 and complex 8. Real orders 44 and 45 and complex order 11 still tie at equal prices in the tested menus.

[Fixed-rank map check](matrix-multiplication/fixed_origin.py) · [Induction verifier](matrix-multiplication/pinned_prices.py) · [All 8,192 comparisons](matrix-multiplication/sheared-orders.tsv) · [Order checker](matrix-multiplication/sheared_orders.py)

## Every multiplication price at every power of two from 2,048

Let one variable multiplication cost any amount from one addition up to counting products alone. At the six powers of two from 2,048 through 65,536, torsor grids save **at least 2.84% for real matrices and 0.79% for complex matrices** throughout this price range. The [uniform proof](matrix-multiplication/weighted-tail.md) guarantees **at least 1% in both fields at every integer order from 131,072**. Together they cover every power of two from 2,048 without an upper cutoff. Both sides can change circuits as the price changes, with the same control as above.

At real order 4,096 the two endpoints illustrate why the comparison requires different circuits.

| What is minimized | Control | Grid witness | Reduction |
|---|---:|---:|---:|
| All arithmetic at equal prices | 41,943,103,808 | 39,972,019,008 | 4.70% |
| Variable products alone | 9,651,475,200 | 9,078,049,232 | 5.94% |

The grid used in the first row has 16,368,568,832 products. It would lose in the second row. The proof specifies a circuit throughout each of 132 exact price intervals. It counts real operations for one dense product, with Cartesian input and output for complex data. GPU timings remain open.

[Six-order comparison](matrix-multiplication/price-curves.md) · [Control prices](matrix-multiplication/price-controls.tsv) · [Interval witnesses](matrix-multiplication/price-intervals.tsv) · [Six-order verifier](matrix-multiplication/price_curves.py) · [750 large-order intervals](matrix-multiplication/weighted-tail.tsv) · [Uniform verifier](matrix-multiplication/weighted_tail.py)

## Earlier equal-price comparison with grids and two lifts

This comparison isolates grids and the exchange of two lifts. It predates the free origin, the shorter closing sums and the new placement of Cartesian conversion. Its smaller-order ties apply to these earlier circuits.

**At every power of two from 2,048, the combined construction saves at least 2% of the arithmetic in both fields.** At every multiple of 1,024 from 2,048 the bound is 0.75%. At every multiple of 128 from 3,456 it is 0.4%. All three guarantees continue without an upper cutoff.

The control optimizes 179 square steps including 28 LITA bases, shares paths, and has the same shortened linear maps, binary basis changes, rectangular split, complex coordinate options and tiled border. The new construction can also use **torsor grids** and **exchange the order of the linear maps in two tensor factors**. The exchange does each expensive change of coordinates before expanding the other factor. Both methods pay for all real additions, subtractions, scalar products and nonunit scalings for one dense product, including conversions and assembly.

| Order | Real operations saved | Complex operations saved |
|---:|---:|---:|
| 1,024 | 0% | 0% |
| 2,048 | 2.9833% | 3.3388% |
| 4,096 | 4.6994% | 4.9050% |
| 8,192 | 5.2103% | 2.2845% |
| 13,312 | 1.6845% | 1.3352% |
| 16,384 | 3.5827% | 3.9817% |
| 25,600 | 1.5688% | 1.0773% |
| 32,768 | 4.4445% | 4.9173% |
| 65,536 | 5.1012% | 12.3760% |

At 4,096 real the grids give the entire saving. At 25,600 real the grids tie the control and the exchange removes 100,305,088,800 linear operations while preserving all 2,289,779,310,000 variable products. At 13,312 real the cheaper circuit uses **more** products. The percentages measure total arithmetic. The [product count question](#a-product-count-guarantee-from-order-7680) is separate. No GPU speedup or minimum rank follows.

**For arbitrary integer orders**, including unaligned sides, the minimum saving is 0.01% from 3,687 real and 3,656 complex. It reaches 0.5% from 5,953 real and 3,658 complex and 1% from 60,490 real and 38,659 complex. The immediately preceding orders for the first guarantee tie. Smaller practical orders such as 128, 256 and 1,024 also tie.

[Proof and comparison contract](matrix-multiplication/double-lift.md) · [Four prices by order](matrix-multiplication/double-lift.tsv) · [Finite verifier](matrix-multiplication/lift_comparison.py) · [Unbounded proof checker](matrix-multiplication/grid_tail.py) · [Interval certificates](matrix-multiplication/grid-tail.tsv)

## Earlier comparison isolating the torsor grids

This comparison predates the common corner change and the exchange of two lifts. Its control and percentages use the earlier prices throughout.

For all 16 multiples of 4,096 through 65,536, adding the grids saves **at least 3.2374% for real inputs and 2.2984% for complex inputs**. The control uses the same optimized recursion, including path sharing, the shorter order-four and rectangular maps and 28 LITA bases. The second comparison gives the control the previous grids too, isolating the extra saving from the revised grid maps.

| Order | Real vs no grids | Real vs original grids | Complex vs no grids | Complex vs original grids |
|---:|---:|---:|---:|---:|
| 1,024 | 0 | 0 | 0 | 0 |
| 2,048 | 2.987370% | 0.122379% | 3.341516% | 0.082723% |
| 4,096 | 4.701770% | 0.072301% | 4.906531% | 0.048595% |
| 8,192 | 5.229434% | 0.039128% | 2.298422% | 0.026310% |
| 16,384 | 3.594692% | 0.023248% | 3.989960% | 0.011874% |
| 32,768 | 4.451641% | 0.010334% | 4.922102% | 0.007076% |
| 65,536 | 5.105315% | 0.006115% | 12.378449% | 0.000462% |

These are counts of real arithmetic operations for one exact dense product, including linear maps, padding, border assembly and complex conversion. The comparison gives no GPU timing or tensor-rank improvement.

Across the **512 multiples of 128** through 65,536, the revised grids win at **458 real** and **448 complex** sizes against either control. The rest tie. The last ties across all integer orders checked are **50,448 real** and **38,100 complex**. At 4,096 real the original and revised grids use the same point products. Reusing sums across addresses saves 24,796,800 additions and pruning unused fibres saves another 4,124,160.

[Proof, examples and reproduction](matrix-multiplication/aligned-maps.md) · [Three prices and borders at each sampled order](matrix-multiplication/grid-isolation.tsv) · [Integer verifier](matrix-multiplication/grid_isolation.py)

The saving against the no-grid control is **at least 1% in both fields at every integer order from 3,698 through 4,654**, including the unaligned sizes around 4,096. The [six intervals around powers of two](matrix-multiplication/aligned-maps.md#how-far-the-1-saving-persists) cover 7,265 orders.

## Combined improvements against the earlier reference

When the reference keeps its earlier path and map prices, the full set of changes saves arithmetic at **every real order from 228 and every complex order from 148**, with no upper cutoff. This comparison also credits improvements that work without a torsor grid. The uniform lower bound of about 8.1 × 10⁻¹⁷ of reference cost is too small to imply a practical speedup.

[Combined changes](matrix-multiplication/aligned-costs.tsv) · [Original proof and comparison](matrix-multiplication/grid-reuse.md) · [Earlier grid prices](matrix-multiplication/grid-reuse.tsv) · [Binary map lower bound](matrix-multiplication/binary-obstruction.md)

## Earlier comparison isolating path sharing

**Sharing recursive linear maps saves at least 0.1% of the arithmetic at every real order from 496 and every complex order from 148.** This compares with the optimized independent recursion using exactly the same shortened maps, 179 square steps, complex conversions and tiled border. There is no upper cutoff. Both sides already have the 28 pinned LITA bases.

Adding torsor grids to the available circuits raises the guarantee against that independent recursion to **1% from 5,959 real or 3,688 complex** and **3.5% at every power of two from 2,048**. Those percentages count real operations for a single exact product. Kernel throughput remains unmeasured for this construction.

| Order | Real independent | Real with paths | Saved | Complex independent | Complex with paths | Saved |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 896,231,168 | 891,688,256 | 0.507% | 2,646,800,640 | 2,630,969,280 | 0.598% |
| 1,664 | 3,475,961,728 | 3,451,052,608 | 0.717% | 10,280,494,080 | 10,237,504,320 | 0.418% |
| 3,328 | 23,813,258,240 | 23,708,961,344 | 0.438% | 70,782,821,376 | 70,446,005,952 | 0.476% |
| 4,096 | 42,246,601,472 | 41,951,312,192 | 0.699% | 126,044,352,768 | 125,123,242,944 | 0.731% |
| 8,192 | 295,268,872,192 | 290,344,470,480 | 1.668% | 836,114,027,008 | 820,956,061,936 | 1.813% |
| 16,384 | 1,918,312,034,304 | 1,883,014,239,024 | 1.840% | 5,550,568,256,512 | 5,446,086,385,552 | 1.882% |

The table isolates sharing with grids disabled on both sides. In a four-term path, one pair of terms shares a left input, another shares a right input, and the third shares an output wire. Combining the last pair before decoding saves a linear map. At 4,096 real this removes 295,289,280 operations while both circuits use 17,431,644,160 scalar products.

**With the earlier grid maps on both sides**, [giving them the same grid search](matrix-multiplication/path-sharing.md#when-both-sides-can-use-grids) gives 18 real wins and 23 complex wins across 64 multiples of 128 through 8,192. The remaining cases tie, including 2,048, 4,096 and 8,192 in both fields. The biggest complex saving in this test is 1.601% at 5,888.

[Equal-grid comparison](matrix-multiplication/path-grid-control.tsv) · [Proof and worked example](matrix-multiplication/path-sharing.md) · [Prices and product counts](matrix-multiplication/path-samples.tsv) · [Verification](matrix-multiplication/path_bounds.py) · [Dense exact tests](matrix-multiplication/path_product.py)

## Earlier grid comparison with independent children

**With the earlier map prices, every multiple of 128 from 3,456 onward saves arithmetic for both real and complex inputs.** This includes all 481 multiples of 128 from 4,096 through 65,536. At every multiple of 4,096 the guarantee is at least **4%** for both fields, with no upper cutoff.

**Without a divisibility condition**, the construction saves arithmetic at every order from **3,686 for real inputs** and **15,514 for complex inputs**. The minimum guaranteed saving in those ranges is 0.01%. For a uniform 1% saving, the sufficient orders are 38,644 and 25,214 respectively.

The [reference](matrix-multiplication/batch-only.md) optimizes 179 square steps including 28 pinned LITA bases, rectangular recursion, coordinate changes and a tiled border. The two sides pay the same rates for all real arithmetic, including additions, multiplications, fixed scalings, padding, conversions and assembly. The candidate also uses torsor grids. These counts give no GPU performance guarantee.

| Order | Real inputs, arithmetic saved | Complex inputs, arithmetic saved |
|---:|---:|---:|
| 1,024 | 0.000000% | 0.000000% |
| 2,048 | 3.755506% | 4.107041% |
| 3,456 | 4.511882% | 4.893936% |
| 3,686 | 0.038810% | 0.725163% |
| 3,688 | 0.547901% | 1.230358% |
| 4,096 | 5.457534% | 5.661333% |
| 8,192 | 7.143247% | 4.933692% |
| 10,000 | 8.325355% | 4.660895% |
| 11,392 | 4.288517% | 0.206798% |
| 15,514 | 3.614493% | 0.035695% |
| 15,552 | 3.486167% | 0.040039% |
| 16,384 | 6.111436% | 6.313370% |
| 16,640 | 0.394691% | 0.030851% |
| 16,768 | 2.834007% | 0.549643% |
| 24,576 | 6.431116% | 6.856669% |
| 25,205 | 0.651611% | 0.503959% |
| 25,206 | 0.651215% | 0.565902% |
| 32,768 | 6.698341% | 7.044884% |
| 33,536 | 0.291975% | 1.932002% |
| 65,536 | 7.122438% | 14.080670% |

At order 25,205, [three changes to the order-five formula](matrix-multiplication/cycle-savings.md#fourteen-triples-in-the-order-five-tensor) create fourteen signed relations on 42 of the 93 input forms. These let three torsor grids share work. At 15,552, [a restriction to 972 digit triples](matrix-multiplication/cycle-savings.md#a-grid-of-capacity-972-at-order-15552) removes grid points while keeping enough positions to hold each block. The proof charges every change to the formulas.

Three other changes close the former ties at 11,392, 16,640, 16,768 and 33,536. A restriction removes unused ordered pairs on the six-label cycle. A common choice of three labels concentrates padding in the last contracted position. Six simultaneous rectangular products cover the border around a smaller square core. The [worked examples](matrix-multiplication/cycle-savings.md#three-constructions-for-the-remaining-multiples-of-128) include each cost and its reference.

This earlier grid comparison has ties at smaller orders, including 3,328 in both fields, 3,685 for real inputs and 15,513 for complex inputs. The result concerns the specified family of circuits. Minimum tensor rank, memory traffic, numerical error and execution time are separate questions.

[Proof and full bounds](matrix-multiplication/cycle-savings.md) · [Exact prices and plans](matrix-multiplication/cycle-samples.tsv) · [Finite verification](matrix-multiplication/cycle_prices.py) · [Infinite-range argument](matrix-multiplication/batch-only.md) · [347 interval witnesses](matrix-multiplication/batch-only.tsv)

## What further savings persist when both sides can batch

**The saving persists at every real order from 259 and every complex order from 165.** This [comparison](matrix-multiplication/live-fibres.md) now gives both sides the same three-point coordinates for complex numbers, shared expressions at order four, 179 square steps, five square grids, rectangular and paired batches where applicable, and an optional tiled remainder. The reference uses the previously recorded grid encoders. The candidate also prunes unused sums and uses the revised real maps.

| Inputs | Guarantee through order 65,536 | Guarantee with no upper cutoff | Last tie |
|---|---:|---:|---:|
| Real | 0.00512% from 259 | 0.00001% from 259 | 258 |
| Complex | 0.00255% from 165 | 0.00001% from 165 | 164 |

These are small reductions in total real arithmetic for one exact matrix product. They include linear maps, fixed scales, padding, conversion and output reconstruction. Memory traffic, numerical stability and GPU throughput require separate measurements. The guarantees apply to the specified family of circuits.

Both sides use the [28 pinned LITA bases](matrix-multiplication/weighted-cover.md) among their options. The reference already benefits from earlier improvements to the LITA maps. Against the earlier 35-base recursion with the original map prices, the [combined saving](matrix-multiplication/live-fibres.md#the-comparison) is at least 0.6% from order 228 real or 165 complex.

| Order | Real reference | Real revised | Saved | Complex reference | Complex revised | Saved |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 135,382,016 | 134,327,040 | 0.779259% | 393,823,488 | 391,713,536 | 0.535761% |
| 1,024 | 904,414,976 | 900,195,072 | 0.466589% | 2,663,168,256 | 2,654,728,448 | 0.316909% |
| 2,048 | 6,155,508,992 | 6,138,629,376 | 0.274220% | 18,263,074,560 | 18,229,315,328 | 0.184850% |
| 3,072 | 18,934,717,680 | 18,896,738,544 | 0.200579% | 56,339,307,216 | 56,263,348,944 | 0.134823% |
| 4,096 | 42,377,542,400 | 42,310,023,936 | 0.159326% | 124,418,138,080 | 124,306,281,088 | 0.089904% |
| 6,144 | 130,137,784,776 | 130,076,232,624 | 0.047298% | 367,757,504,864 | 367,662,903,904 | 0.025724% |
| 8,192 | 279,522,290,560 | 279,412,864,512 | 0.039148% | 818,668,243,840 | 818,270,610,368 | 0.048571% |
| 12,288 | 841,055,720,384 | 840,866,518,464 | 0.022496% | 2,424,049,753,536 | 2,423,155,078,224 | 0.036908% |
| 16,384 | 1,853,379,453,440 | 1,852,584,186,496 | 0.042909% | 5,338,416,569,344 | 5,336,826,035,456 | 0.029794% |
| 21,504 | 4,025,825,189,852 | 4,025,226,844,668 | 0.014863% | 11,661,237,649,768 | 11,660,554,238,732 | 0.005861% |
| 32,768 | 12,538,373,465,600 | 12,531,625,761,280 | 0.053816% | 36,295,943,091,712 | 36,244,702,277,120 | 0.141175% |
| 59,319 | 64,101,727,163,600 | 64,042,107,960,400 | 0.093007% | 181,619,982,242,514 | 181,535,705,730,954 | 0.046403% |
| 65,536 | 81,503,721,541,184 | 81,441,176,740,480 | 0.076739% | 221,844,838,650,112 | 221,719,749,048,704 | 0.056386% |

**Why the earlier ties disappear.** In a product of nine torsors, an intermediate sum can be nonzero yet reach no point used in the final contraction. Propagating the required point sets backwards removes those sums. At complex orders 21,504 and 59,319 the grid and all bilinear products stay fixed. Pruning alone removes 683,411,036 and 84,276,511,560 real additions respectively. The [full tables](matrix-multiplication/live-fibres.md#practical-prices) separate this effect from earlier improvements in the maps.

[Proof](matrix-multiplication/live-fibres.md) · [Fibre construction](matrix-multiplication/live_fibres.py) · [Order check](matrix-multiplication/live_fibres_check.py) · [Infinite range](matrix-multiplication/live_cover.py) · [Practical prices](matrix-multiplication/live_prices.py) · [Order-four circuit](matrix-multiplication/four-maps.md) · [Earlier comparison](matrix-multiplication/transported.md)

## Earlier comparison against 35 unbatched bases

**Every integer order from 25,250 has a circuit saving at least 0.5% of total real arithmetic against our optimized unbatched recursion.** The comparison charges input maps, fixed scalings, products, output reconstruction and padding. Both sides have the same improved LITA maps, 35 square bases, rectangular decomposition, classical stopping, optional remainder and conversion to three real products for complex inputs.

| From order | 25,250 | 26,000 | 30,000 | 40,000 | 50,000 | 65,536 | 131,072 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Guaranteed saving | 0.5% | 1% | 1.5% | 2% | 3% | 4% | 10% |

The construction groups terms of a single matrix product. The guarantee uses both the earlier batches and the new weighted sections. A second proof **requires a weighted 24-row batch** and allows ordinary leftovers. It saves at least 1.5% from 40,000 complex and 51,200 real.

How much do the weighted sections add? The **total** columns compare the combined menu to unbatched recursion. The **extra** columns compare to the same search with the earlier 12-, 14- and centered 24-row schedules already available. At 8,192 the earlier batches give the entire saving. At 40,000 the weighted grid lowers the cost again.

| Order | Complex total | Complex extra | Real total | Real extra |
|---:|---:|---:|---:|---:|
| 4,096 | 4.030% | 0% | 0% | 0% |
| 4,608 | 0% | 0% | 0% | 0% |
| 6,144 | 5.115% | 0% | 4.601% | 0% |
| 8,192 | 3.322% | 0% | 7.341% | 0% |
| 16,384 | 5.468% | 0% | 5.768% | 0% |
| 32,000 | 11.112% | 2.435% | 8.065% | 0% |
| 32,768 | 6.063% | 0% | 5.584% | 0% |
| 40,000 | 12.690% | 3.598% | 9.271% | 0.851% |
| 65,536 | 16.547% | 2.660% | 10.544% | 1.247% |

These are exact-arithmetic circuit comparisons. The incremental effect of adding only the weighted grids to that earlier menu still has ties.

[Proof and operation counts](matrix-multiplication/section-total.md) · [Map charges](matrix-multiplication/section_arithmetic.py) · [484 interval witnesses](matrix-multiplication/section-total.json) · [Verifier and plan lookup](matrix-multiplication/section_total.py)

## A product-count guarantee from order 7,680

**Every integer order from 7,680 admits an exact algorithm using at least 1% fewer bilinear products than the padding-free LITA-32 power law $n^{\log_{32}14180}$.** The [proof](matrix-multiplication/weighted-sections.md) also covers fully charged recursion using the listed square bases, arbitrary rectangular Hopcroft–Kerr factors, padding and independently evaluated splits.

| From order | 7,680 | 9,728 | 12,288 | 16,384 | 20,000 | 32,768 | 65,536 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Guaranteed reduction vs the power law | 1% | 4% | 5% | 8% | 11% | 14% | 20% |

The construction gives each tensor slot its own excluded point. Representatives of a weighted quotient can move by constants while preserving all pairings. Choosing their zeros separately lets one grid cancel every repeated omission. For even digit lengths all one-coordinate maps use only signs, sums and copies.

**What the change itself buys.** Both columns below already have the earlier batch formulas and identical options for remainders and padding. Each side chooses its own least costly plan within the tested menu. This isolates a smaller saving and exposes ties.

| Order | Earlier bilinear products | With weighted sections | Incremental saving |
|---:|---:|---:|---:|
| 1,024 | 201,072,400 | 201,072,400 | 0% |
| 2,048 | 1,325,118,120 | 1,296,864,176 | 2.132% |
| 4,096 | 8,850,410,282 | 8,714,070,264 | 1.540% |
| 4,608 | 13,373,214,720 | 13,373,214,720 | 0% |
| 6,144 | 27,060,047,410 | 26,850,646,230 | 0.774% |
| 8,192 | 54,595,044,930 | 54,264,125,510 | 0.606% |
| 16,384 | 326,040,952,622 | 324,311,845,968 | 0.530% |

The count excludes linear operations. No timing or GPU speedup follows. The next section measures total arithmetic on a different circuit.

[Proof and matched comparison](matrix-multiplication/weighted-sections.md) · [Exact integer maps](matrix-multiplication/weighted_sections.py) · [228 interval witnesses](matrix-multiplication/section-cover.json) · [Verifier](matrix-multiplication/section_cover.py)

## Arithmetic at practical orders

**Reweighting LITA's triangle terms saves at least 0.01% of total arithmetic at every order from 148 for complex inputs and 210 for real inputs.** This holds against a reference that already shares the same sums. There is a tie one order earlier in each case.

A rank-one tensor lets us move a constant among its three factors while keeping their product unchanged. Putting the closing weight on the left makes many triangles reuse the same weighted entries. At base order 32 this cuts the extra triangle scalings from 1,920 to 1,024. Both ways use 14,180 bilinear products. The extra saving disappears if fixed scalings are free.

The **total** columns include a separate improvement from sharing sums, measured against our previous factored LITA costs. The **weight only** columns measure the extra reduction after that reuse. Each side independently optimizes the same 35 square bases, rectangular recursion, classical stopping, optional narrow remainder and, for complex inputs, conversion to three real products.

| Order | Complex total | Complex weight only | Real total | Real weight only |
|---:|---:|---:|---:|---:|
| 256 | 6.269% | 0.1912% | 1.516% | 0.2741% |
| 1,024 | 4.665% | 0.0666% | 6.739% | 0.0983% |
| 2,048 | 2.756% | 0.0386% | 4.043% | 0.0573% |
| 4,096 | 1.606% | 0.0222% | 2.378% | 0.0331% |
| 4,608 | 1.766% | 0.2478% | 2.178% | 0.0308% |
| 6,144 | 4.805% | 0.2036% | 1.737% | 0.0252% |
| 8,192 | 7.039% | 0.2014% | 2.841% | 0.2867% |
| 16,384 | 8.094% | 0.1207% | 8.250% | 0.1754% |

The total saving is at least **0.6% from 165 complex and 228 real**. These results concern real arithmetic operations for one dense product. GPU performance and floating-point accuracy of these circuits remain unmeasured.

[Proof, exact prices and repriced batches](matrix-multiplication/weighted-cover.md) · [Signed circuits and tests](matrix-multiplication/weighted_lita.py) · [Integer verifier](matrix-multiplication/weighted_cover.py)

## Projected batches against the earlier recursive costs

The next comparison uses the previous factored LITA maps on both sides. Giving both sides the improved maps above changes the result at some orders. At 4,096 real, the best tested whole-order batch costs 0.91% more than the improved unbatched reference. At 6,144 real it saves 4.60%. [Updated comparison](matrix-multiplication/weighted-cover.md#what-happens-to-the-earlier-batches)

**For every order from 6,629 for complex inputs and 9,807 for real inputs, the new circuits use at least 0.5% fewer real arithmetic operations than the optimized reference.** The theorem covers odd orders and gaps between convenient sizes. At smaller orders, wins and losses alternate.

Both sides choose among 28 even LITA bases through size 64, Strassen–Winograd, six smaller schemes, Hopcroft–Kerr rectangular multiplication and classical stopping at any size. Both can separate a narrow remainder once. For complex matrices the reference and candidate can switch to three real products at any square recursion level. The counts for one dense product include all padding, additions, fixed scalings and reconstruction. The [proof and complete table](matrix-multiplication/packing-cover.md) give the exact comparison family and costs for both input types.

| Order | Complex reference | Complex with batches | Complex saving | Real saving |
|---:|---:|---:|---:|---:|
| 1,024 | 2,889,751,552 | 3,395,451,392 | -17.50% | -30.13% |
| 2,048 | 19,563,332,608 | 19,851,238,058 | -1.47% | -8.48% |
| 3,072 | 60,185,113,600 | 58,938,492,018 | 2.07% | -2.95% |
| 4,096 | 134,283,615,232 | 128,419,575,520 | 4.37% | 0.82% |
| 4,608 | 185,728,188,416 | 189,602,977,730 | -2.09% | -3.52% |
| 6,144 | 414,805,765,120 | 375,756,174,304 | 9.41% | 6.25% |
| 8,192 | 929,346,454,528 | 841,131,274,696 | 9.49% | 9.97% |
| 10,000 | 1,657,851,312,896 | 1,495,760,938,629 | 9.78% | 7.55% |
| 12,288 | 2,875,038,576,640 | 2,463,182,275,456 | 14.33% | 12.32% |
| 16,384 | 6,280,393,535,096 | 5,469,392,113,664 | 12.91% | 13.24% |

The [twelve-row construction](matrix-multiplication/projected-grid.md) is unique up to relabeling under its two-label cover conditions. Its three binary trees minimize their projected addition counts for every digit length from two onward. This lets us pack six terms from each of two real products and pay separately for the two remaining terms. At complex order 3,072, keeping the full fourteen terms together still loses. Using twelve saves 2.07% against the optimized reference. At real order 4,096 a rectangular outer decomposition with fourteen grouped terms wins.

Negative savings mean more operations. No GPU throughput or finite-precision guarantee follows. The [previous GPU measurements](#matched-gpu-timings-with-a-separate-correction-pass) concern a different algorithm.

[All-order verifier](matrix-multiplication/packing_cover.py) · [Classification](matrix-multiplication/cover_class.py) · [Tree minimum](matrix-multiplication/tree_minimum.py) · [Earlier remainder proof](matrix-multiplication/rim-cover.md) · [Square recursion](matrix-multiplication/arithmetic-cover.md) · [Base costs](matrix-multiplication/practical_bases.py)

## Can repeated blocks eliminate cross terms?

[An exact identity on six cyclic torsors](matrix-multiplication/paired-six.md) allows eight classical block products to share one grid. Two unintended terms cancel because a coordinate permutation gives them the same three arguments with opposite signs. Forbidding every unintended partition limits this balanced construction to six rows.

The [earlier eight-row construction](matrix-multiplication/paired-six.md) uses explicit corrections and loses at every order in its classified family. Changing to [one weighted grid](matrix-multiplication/weighted-sections.md#what-changes-on-six-labels) gives a win at 338. The old cost is 10,718,064, the recursive reference with rectangular peeling uses 10,668,848 and the weighted formula uses **10,422,082**. At 512 the weighted formula still loses. The all-order bound above uses nine labels.

## Earlier centered products on nine cyclic torsors

**Every integer order $n\ge10{,}000$ has a bilinear construction below $n^{\log_{32}(14180)}$.** This is the padding-free power law of the [LITA-32 recursion](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/README.md#lita). It equals the actual recursive count at powers of 32. The construction also strictly improves the previous mixed-input calculator throughout that range.

| From order | 10,000 | 12,288 | 16,384 | 32,768 | 65,536 | 100,000 |
|---|---:|---:|---:|---:|---:|---:|
| Guaranteed product reduction against the power law | 1% | 2% | 5% | 8% | 10% | 14% |

[Proof for every order](matrix-multiplication/order-cover.md) · [134 integer interval witnesses](matrix-multiplication/order-cover.json) · [Verifier and plan lookup](matrix-multiplication/order_cover.py)

Each translated section sums to zero on one coordinate. On a coordinate shared by two inputs, the sections use the same origin and their pairing returns a Kronecker delta. This lets a single grid compute several matrix products. A short list of corrections cancels the remaining cross terms. The [explicit supports and proof](matrix-multiplication/centered.md) build on [Solomonik and Bläser's tensor contraction aggregation](https://arxiv.org/pdf/2610.26563v2#page=29). At exactly 28 simultaneous products of order $t^3$, the new construction saves $5(t+1)^7+3(t+1)^6$ bilinear products against their equation (156).

### Matched comparisons at practical orders

The columns count **complex scalar multiplications** for one product under the bilinear model. Both searches have the same outer tensors, single-product circuits and padding choices. The reference includes all five exact square batch formulas in Solomonik and Bläser's Table 3. The new column includes [shorter correction grids](matrix-multiplication/shortened.md) and [sparse sections](matrix-multiplication/sparse-grid.md). [Full product comparisons, including mixed scalar schedules](matrix-multiplication/batch-comparison.md)

| Order | Bilinear reference | With new batches | Reduction |
|---:|---:|---:|---:|
| 1,024 | 201,072,400 | 201,072,400 | 0.000% |
| 2,048 | 1,351,819,707 | 1,325,118,120 | 1.975% |
| 3,072 | 4,261,625,379 | 4,162,608,239 | 2.323% |
| 4,096 | 9,298,091,736 | 9,084,479,040 | 2.297% |
| 6,144 | 28,988,558,632 | 28,052,770,318 | 3.228% |
| 8,192 | 61,663,043,831 | 54,595,044,930 | 11.462% |
| 10,000 | 110,265,117,308 | 95,728,474,656 | 13.183% |
| 12,288 | 179,241,010,238 | 162,367,544,102 | 9.414% |
| 16,384 | 372,324,824,994 | 326,040,952,622 | 12.431% |
| 32,768 | 2,349,937,167,564 | 2,268,955,109,793 | 3.446% |

[Unequal digit lengths](matrix-multiplication/asymmetric.md) give a separate count of 27,466,896,124 at 6,144. That construction changes the splits, so it is excluded from this table. The [original fixed-schedule arithmetic analysis](matrix-multiplication/batch-linear.md) counts a full 24-product batch. The optimized arithmetic comparison above also varies the block sizes and the recursion.

Two separate results explain the limits of changing a few LITA terms at a time. [The rank obstruction](matrix-multiplication/path-obstruction.md) rules out improvements confined to individual components at orders 32 and 1,024. [Disjoint two-by-two products](matrix-multiplication/cube-packing.md) reduce the third tensor power, with much smaller savings than batching.

## Earlier paired-leaf construction

**A uniform saving in arithmetic.** For every order above 32, grouping leaves by a common input and reconstructing the translated corrections saves more than **0.05% of all real arithmetic** against the same padded LITA-32 recursion with independent paired leaves. The bound counts sparse transforms, balancing and interpolation. For orders from 512 up the increase in side length from padding is at most 6.25%. [Proof, scope and padding rule](matrix-multiplication/grouped-cost.md)

| Order | Real operations saved at least | Minimum reduction, rounded down |
|---:|---:|---:|
| 2,048 | 394,363,320 | 0.639% |
| 3,072 | 928,236,612 | 0.588% |
| 4,096 | 1,686,570,992 | 0.538% |

Most of the bound comes from forming identical inputs once. At two levels this removes 5.586% of final sparse input reads. The grouped schedule is unmeasured. Its design follows from [counting the extra accesses in the timed code](matrix-multiplication/matched.md#a-schedule-that-reuses-the-input-as-well-as-its-correction).

### Matched GPU timings with a separate correction pass

**The counted circuits did not produce a reliable GPU speedup.** A matched test on Apple M5 ran the independent and shared circuits with the same two LITA-32 levels, orientations, complex64 data and compensated internal arithmetic. Times cover both transforms, the scalar leaves, all correction work and reconstruction. Both versions passed full-output accuracy checks.

| Order | Independent GPU ms | Shared GPU ms | Shared wins | Median paired time change |
|---:|---:|---:|---:|---:|
| 2,048 | 1,862.84 | 1,834.03 | 4/8 | +3.08% |
| 3,072 | 4,705.02 | 4,914.53 | 0/8 | +4.83% |
| 4,096 | 9,085.40 | 9,614.17 | 2/8 | +5.19% |

Each time column gives the median for that method. The last column takes the median of within-round ratios. Positive values mean sharing took longer. At 2,048 the summaries disagree. Reciprocal binary scaling brought both 2,048 relative errors from 0.0259 down below $7\times10^{-8}$. [Matched timings, stability analysis and raw samples](matrix-multiplication/matched.md)

### A whole-tile result for every order

The timing results motivated a different use of the torsor. **Sum the pure corrections before interpolating.** The two elliptic orbits then save both products and additions in a transpose-based algorithm for noncommuting tiles. For every positive order $n$, use the same padding and put $p=\lceil n/52\rceil$. The orbit step removes at least $1/384$ of the input-dependent complex products compared to the same circuit with interpolation off.

With the same 48 outer products and ordinary complex dots, the full schedule costs fewer real arithmetic operations than the LITA-13 inner schedule for $n\ge2237$, even giving the latter its inner linear maps for free. Other blockings can cost less. At 4,096, one LITA-32 level beats this construction on product count. There is no measured speed claim for the whole-tile construction. [Derivation, cost model, checks and comparison](matrix-multiplication/whole-tiles.md)

### Complex scalar products

For $n=4\cdot32^m$, use the pinned LITA-32 tensor at each outer level. Choose the cheaper input side on which to share the paired leaf's corrections. Four pairs of input forms translated along the same trace direction give one more relation on each side. The combined construction costs $40\cdot14180^m+6B_m$, where $B_m/14180^m$ decreases to zero. Its relative saving against independent 46-product leaves tends to $6/46$, about **13.04%**. The incremental saving against an already shared schedule tends to zero as a fraction of total products. The exponent is unchanged.

| Size | Reference recursion | Only repeated right lines shared | Either side and trace pairs |
|---:|---:|---:|---:|
| 1,024 | 201,072,400 | 201,072,400 | 201,072,400 |
| 2,048 | 1,407,506,800 | 1,387,686,769 | 1,381,396,371 |
| 3,072 | 4,222,520,400 | 4,163,060,307 | 4,144,189,113 |
| 4,096 | 9,249,330,400 | 9,130,410,214 | 9,092,667,826 |
| 8,192 | 63,538,878,400 | 62,983,917,532 | 62,807,786,388 |
| 16,384 | 447,989,307,200 | 436,084,661,844 | 434,348,511,996 |

The reference uses two levels of LITA-32 followed respectively by scalar, seven-product, 21-product, 46-product, 316-product and LITA-16 leaves. At 16,384 both sharing columns use the elliptic 2,196-product leaf. At 4,096 the saving comes from sharing and trace translations alone. The eight-point elliptic interpolation has a diminishing fractional contribution under LITA recursion. [Derivation, alternative comparisons and exact certificates](matrix-multiplication/retained-advantage.md)

### Separate comparison of real GEMM formulas

For a fixed real GEMM scheme $G$, assume exact linear maps and independent bounded relative perturbations on the real products. The symmetric projection of the two orbits recovers [Dai and Lim's formula](https://arxiv.org/pdf/2207.08769#page=14). Its worst-case unit-input error is exactly $1/\sqrt3$ times that of Gauss 3M at **every shape and recursion depth**. This is optimal among three-product scalar decompositions tensored with $G$. [Proof, assumptions and equality case](matrix-multiplication/product-errors.md)

The following medians are **milliseconds per single complex64 product** on Apple M5, with all methods timed by native Metal timestamps. The projected four-product control keeps the product that the orbit relation recovers. All methods use the same real MPS GEMM engine. The measurements include packing and reconstruction. The float32 GEMM runs below use different internal arithmetic from the two-level scalar circuit timed above.

| M × K × N | Projected four | Projected three | Gauss 3M | LITA-16 Gauss | LITA-16 projected |
|---|---:|---:|---:|---:|---:|
| 1,024 × 1,024 × 1,024 | 4.054 | 2.996 | 3.145 | 10.071 | 9.920 |
| 2,048 × 2,048 × 128 | 3.316 | 2.734 | 2.603 | 18.764 | 18.651 |
| 2,048 × 2,048 × 2,048 | 51.392 | 37.901 | 36.504 | 71.087 | 71.690 |
| 4,096 × 4,096 × 128 | 20.832 | 16.017 | 16.659 | 100.541 | 103.980 |
| 4,096 × 4,096 × 4,096 | 515.355 | 388.445 | 391.269 | 419.621 | 413.502 |

At 4,096 square the projected formula won seven of twelve paired rounds against Gauss. In a larger repeat it won eight of sixteen. Both LITA-32 variants failed the preset accuracy threshold in that repeat. The projected formula gave lower relative error than Gauss on all five fixtures. [Native protocol, all LITA results, accuracy failures and samples](matrix-multiplication/native-metal.md)

## Counts for small matrices

Each multiplication of two input-dependent complex scalars costs one. Additions and multiplications by fixed constants are free. **Scalar formulas** may mix entries of both inputs in either factor of a product. **Bilinear formulas** use products of the form $L(A)M(B)$, with both forms linear. Their minimum count is the tensor rank $R_{\mathbb C}(n)$.

| Matrix size | Scalar formula | Bilinear formula | Ordinary entry-by-entry formula |
|---:|---:|---:|---:|
| 2 | 7 | 7 | 8 |
| 3 | 21 | 23 | 27 |
| 4 | 46 | 48 | 64 |
| 5 | 85 | 93 | 125 |
| 6 | 141 | 153 | 216 |
| 7 | 217 | 249 | 343 |
| 8 | 316 | 336 | 512 |

**At size 3 the answer to “can 22 multiplications suffice?” is yes for complex scalar arithmetic.** Makarov gave a 22-product formula and Rosowski reduced the count to 21. A 22-product *bilinear* formula over the complex numbers remains a separate open question. The recent rank-23 result of Tomar, Rousseau and Rudich covers integer coefficients and the field with two elements. [Makarov](https://doi.org/10.1016/0041-5553(86)90203-X) · [Rosowski](https://arxiv.org/abs/1904.07683) · [Tomar, Rousseau and Rudich](https://arxiv.org/abs/2612.19539)

## What the genus-one torsor contributes

On the manuscript's biquadratic $(1-x^2)v^2+2xv+x^2-1=0$, take two orbits of the four translations by two-torsion. For suitable choices of the two origins, **seven scalar products determine eight products of section values**. The divisor class of the eight points determines exactly when this works. Moving one origin generally restores the eighth independent value. These values occur as actual correction terms inside the block matrix multiplication circuit. [Curve, criterion and matrix construction](matrix-multiplication/two-orbit-interpolation.md)

| Construction on the torsor | Result for arbitrary complex matrices |
|---|---|
| Two four-point orbits | At size 16, two relations save 12 products. The 2,196-product circuit matches all 256 output polynomials. The relations were first found by linear algebra. |
| The same interpolation on a product of curves | At size 64, sharing corrections across two levels takes **104,856** products, down from **105,408** when each outer block is handled independently. The exact evaluator checks all 4,096 entries on a dense fixture. |
| Determinant on pairs of translates | Recovers Rosowski's **21, 46, 85** at sizes 3, 4, 5. [Paired sections](matrix-multiplication/paired-sections.md) |
| Differences of evaluations from a common origin | Recovers the Grochow–Moore simplex formula. Its **25, 61, 121** products at sizes 3, 4, 5 exceed the counts above. [Translated differences](matrix-multiplication/translated-differences.md) |
| Direct orbit trace and Fourier modes | Separated evaluation takes $n^3$ products. Fourier modes give $n$ products for circulants. Retaining the full dense matrix in the tested Fourier construction takes $n^3$. [Separated trace](matrix-multiplication/torsor-sections.md) · [Fourier modes](matrix-multiplication/translation-modes.md) |

The published 14,180-term LITA formula at size 32 gives **99,260** products at size 64 by composition with a seven-product size-2 formula. Sharing repeated right lines gives 98,543. Choosing the side gives 98,304. The trace identity removes one more, giving **98,303**. The exact checker verifies all $32^6$ coefficients of the pinned LITA tensor and the correction ranks on each side. A 64-square execution fixture checks all output entries modulo 65,521. [Pinned LITA formula](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/README.md) · [Right-only checker](matrix-multiplication/lita_orbits.py) · [Combined checker](matrix-multiplication/retained.py) · [Pure Lille comparison](matrix-multiplication/orbit_powers.py)

## Where the counts come from

For the scalar column, pair columns $j<k$. Form the shared product $s_{jk}=b_{jk}b_{kj}$. For each row $i$, form

$$
p_{ijk}=(a_{ij}+b_{kj})(a_{ik}+b_{jk})-s_{jk}.
$$

Add $p_{ijk}$ to both outputs $ij$ and $ik$. For each output $ij$ add the correction

$$
a_{ij}\left(b_{jj}-\sum_{k\ne j}(a_{ik}+b_{jk})\right).
$$

Expansion gives $\sum_k a_{ik}b_{kj}$ at output $ij$. The construction uses $\binom n2$ shared products, $n\binom n2$ mixed products, and $n^2$ corrections. Their sum is $n(n^2+2n-1)/2$ for every positive $n$. The checker counts the actual gates and expands every output in the polynomial ring on the $2n^2$ input entries. [Rosowski, §2](https://arxiv.org/pdf/1904.07683) · [Scalar checker](matrix-multiplication/commutative.py)

For the bilinear column, size 2 uses Strassen's seven products. At sizes 3 through 8 we checked every one of the $n^6$ coefficients of $\operatorname{tr}(ABC)=\sum_{ijk}a_{ij}b_{jk}c_{ki}$ against the stated decomposition, using exact arithmetic. The coefficients of $c_{ki}$ recover entries $(AB)_{ik}$. Size 3 uses Appendix A.3 of Ballard, Ikenmeyer, Landsberg and Ryder. Sizes 4 through 8 use SHA-256-pinned formulas from the Lille catalogue. [Cyclic size-3 formula](https://arxiv.org/abs/1801.00843) · [Lille collection](https://fmm.univ-lille.fr/) · [48-product formula](https://arxiv.org/abs/2506.13242) · [93- and 153-product formulas](https://arxiv.org/abs/2502.04514)

## Searching for fewer products

- **Shared corrections across blocks.** At size 16, two exact linear relations among the outer tensor's 48 right-factor squares remove 12 scalar products. All 256 outputs agree with ordinary multiplication using **2,196** products. At size 25, changing four pairs of outer summands and sharing corrections on either input gives **7,825**, down from 7,905 for independent leaves. A published size-25 scheme already uses 7,507. [Construction, comparisons and verification](matrix-multiplication/shared-corrections.md)

- **Local replacements in the scalar formula.** At size 3, any improvement of the 21-product circuit must change at least eight contributions. This follows from testing all subsets through seven gates while keeping the other contributions fixed. At sizes 4 and 5 we ruled out every replacement of up to four gates by fewer. At arbitrary sizes from 3 up, the two- and three-gate exclusions have uniform proofs. [Proof and counts](matrix-multiplication/local-obstruction.md) · [Larger subsets at size 3](matrix-multiplication/five_gate.py)
- **Size 3, bilinear.** The 23-term formula has seven cyclic triples and two cubes. Hold six triples fixed and try to replace all five remaining terms with four arbitrary rank-one terms. For each of the seven choices, the remaining tensor has matrix rank five when its last two indices are grouped. Four rank-one terms would give rank at most four. Freeing two triples instead leaves a seven-term budget. Twelve of the 21 choices have matrix rank eight. Exterior flattenings and singular-slice arguments settle the other nine. All 21 remainders have exact rank eight, so each replacement requires at least eight products. [Ordinary flattenings](matrix-multiplication/check.py) · [Complete proof and certificate](matrix-multiplication/networks/two-orbit-residuals.md)
- **Sizes 4 and 5, bilinear.** We grouped terms sharing a proportional factor and factored the matrix in the other two slots. The 48-term formula has distinct factors in each slot. In the 93-term formula, we tried both orderings and both unit signs for every eligible pair, giving 48 changes of basis. After each change we tested each slot for compression. The best counts remained 48 and 93. [Search](matrix-multiplication/reductions.py)
- **Restricting a size-5 formula to size 4.** We deleted one coordinate from each of the three index spaces in all 125 ways. The fewest surviving terms was 53. Compressing shared factors in all six slot orders brought that down to **50**. Deleting the third coordinate in each space was the unique winning restriction. Its 50-term formula passed all 4,096 coefficient checks. The independently verified 48-term construction gives the stronger size-4 bound. [Restriction and compression](matrix-multiplication/restrict.py)

## Bounds for any square size

Use `python3 -B batch_compare.py 4096 8192 16384` in `matrix-multiplication/` for a comparison that includes the centered formulas. The original calculator below is kept unchanged so its output can serve as a reproducible baseline.

Given $n$, `counts.py` compares the direct formulas with block decompositions. For a bilinear base of size $d$ using $r$ products, pad to $d\lceil n/d\rceil$ and multiply $r$ smaller blocks recursively. Alternatively take $q=\lfloor n/d\rfloor>0$, recurse on the leading $dq\times dq$ square, and add the $n^3-(dq)^3$ ordinary products outside it. Only bilinear base formulas act on matrix blocks. The innermost scalar computations can exploit commutativity.

For example, at $16\times16$ the direct scalar formula costs 2,296, independent size-4 leaves cost 2,208 and sharing their corrections gives **2,196**. The calculator includes the product-curve construction, the published even-size LITA counts for bases 10 through 64, and the shared-correction construction at every depth for base 32. In the bilinear model it also reports the general Alder–Strassen lower bound $2n^2-1$. [Count calculator](matrix-multiplication/counts.py) · [Alder–Strassen bound](https://epubs.siam.org/doi/10.1137/S0097539703438277)

## Small matrices on Apple M5

The [native comparison](matrix-multiplication/native-metal.md#small-independent-products) gives both LITA and the orbit method a single Metal dispatch and also tests the packed and factored variants. Direct Metal was fastest. Turning on interpolation increased the median time in all six tested batches, even though it reduced scalar products. At size 16 it reduced 2,208 products to 2,196 against LITA's 2,228. At size 32 a Strassen step above the orbit kernel takes 15,372 against LITA's 14,180.

The [earlier host-timed experiment](matrix-multiplication/orbit-bench.json) used [Python dispatch and synchronization](matrix-multiplication/orbit_bench.py). It also checked both size-16 orbit settings on all 131,328 coordinate and coordinate-pair probes. The native test above supersedes those timings. The following older tile experiments use a separate host-timing protocol.

## Tile kernels and changes of basis

The following experiments measure a single large matrix product. They vary the bases in the three matrix index spaces and the choice of dense tile kernel.

Each product of a bilinear formula can operate on whole matrix tiles and use a dense matrix-multiply kernel (GEMM). For example, the size-4 formula forms 48 pairs of tiles and accumulates their products into 16 output tiles. Its practical cost also includes forming those tile sums, memory traffic and scheduling. GPU implementations of Strassen illustrate how the linear operations can be fused into a GEMM kernel. [Huang, Yu and van de Geijn](https://arxiv.org/abs/1808.07984)

The ordered bases in each of the three index spaces form a torsor under $\mathrm{GL}_4$. Changing them coherently preserves $\operatorname{tr}(ABC)$. We searched this freedom for sparser tile sums, then absorbed the transformations into the formula's coefficients. Fourteen elementary shears keep the 48 tile products and reduce additions from **960 to 504** when each linear form is evaluated separately. The counts include input preparation and output accumulation. The comparison is with direct evaluation of the original coefficient tables. Dumas, Pernet and Sedoglavic give an addition schedule with shared intermediates using 289 additions and 26 binary shifts. [Basis search and exact verifier](matrix-multiplication/tile_basis.py) · [Published straight-line program, §7](https://arxiv.org/html/2506.13242v7#S7)

On an Apple M5, the sparse basis reduced median latency against the original basis at all four tested sizes. Native PyTorch MPS complex matrix multiplication was faster than both. This experiment applies the bilinear formula to 48 **complex GEMM tiles**. The 2,196-product construction above uses a different implementation at its leaves. [Metal kernels](matrix-multiplication/gpu_tiles.py) · [Timings and errors](matrix-multiplication/gpu-tiles-result.json)

| Complex64 matrix size | Native GEMM | Original basis, 48 tiles | Sparse basis, 48 tiles |
|---:|---:|---:|---:|
| 256 | 0.834 ms | 0.990 ms | 0.922 ms |
| 512 | 2.210 ms | 3.205 ms | 3.065 ms |
| 1,024 | 7.116 ms | 10.937 ms | 9.726 ms |
| 2,048 | 47.162 ms | 61.629 ms | 53.581 ms |

Both tiled kernels prepare the inputs, execute a batched multiply, and accumulate into a preallocated output. Timings include all three steps. Each median uses 12 synchronized, interleaved runs after warm-up, with inputs and workspace resident on the device. Against a CPU complex128 reference at size 2,048, relative Frobenius errors were $8.11\times10^{-7}$ for native, $1.64\times10^{-6}$ for the original basis and $3.28\times10^{-6}$ for the sparse basis.

### Complex multiplication through three real kernels

The classical 3M decomposition provides another bilinear kernel choice. Write $A=X+iY$ and $B=U+iV$. Compute $P=XU$, $Q=YV$, and $R=(X+Y)(U+V)$. Then $AB=(P-Q)+i(R-P-Q)$. We tested three real FP32 GEMMs on the Apple M5 with complex64 input and output. The timings include packing the interleaved complex inputs into real matrices and combining the outputs. Both the scalar field and the kernel implementation matter for interpreting the count of three. [3M in high-performance matrix multiplication](https://www.cs.utexas.edu/~flame/pubs/blis5_toms_rev2.pdf) · [3M measurements](matrix-multiplication/gpu-gauss-result.json)

| Complex64 matrix size | Native complex GEMM | 3M, one batched call | 3M, three calls |
|---:|---:|---:|---:|
| 256 | 0.805 ms | 0.675 ms | 0.715 ms |
| 512 | 2.089 ms | 1.629 ms | 1.753 ms |
| 1,024 | 4.831 ms | 3.832 ms | 3.946 ms |
| 2,048 | 39.717 ms | 35.251 ms | 32.810 ms |

The batched implementation reduced median time by 11–22% against native in this run. The three-call implementation gave the lowest median at 2,048 with 17.4% lower latency. Its relative Frobenius error there was $1.15\times10^{-6}$ compared with $8.11\times10^{-7}$ for native. The experiment remeasured native in the same interleaved trials as 3M. Absolute native times varied between runs.

### Combining the sparse basis with real kernels

We fused the 48 tile combinations with 3M input packing, executed the resulting 144 real tile products in a single batched GEMM, and fused 3M reconstruction with output accumulation. The comparison includes the faster standalone 3M route from the preceding experiment at each size. Each route ran 12 times in balanced order. [Hybrid measurements](matrix-multiplication/gpu-hybrid-result.json)

| Complex64 matrix size | Native | Standalone 3M | Original basis + 3M | Sparse basis + 3M |
|---:|---:|---:|---:|---:|
| 1,024 | 3.416 ms | **2.668 ms** | 6.165 ms | 4.456 ms |
| 2,048 | 45.431 ms | **36.095 ms** | 49.565 ms | 39.697 ms |

The basis change cut median time by 19.9% at size 2,048 relative to the original-basis hybrid. That moved the implementation below native by 12.6%. At size 1,024 the hybrid still took longer than native. Standalone 3M was fastest at both sizes. At 2,048, relative Frobenius errors against the same CPU complex128 reference were $8.11\times10^{-7}$ for native, $1.15\times10^{-6}$ for standalone 3M and $4.61\times10^{-6}$ for the sparse hybrid.

## Reproduce

For the centered construction, run the commands below from the repository root. The first four checks use NumPy and the included data. The outer composition and graph checks additionally fetch pinned sources.

```sh
cd matrix-multiplication
python3 -B centered.py
python3 -B order_cover.py 10000 16384 32768 3200001
python3 -B batch_compare.py
python3 -B batch_linear.py
python3 -B batch_composition.py
python3 -B path_obstruction.py
python3 -B cube_packing.py
```

From the repository root, use Python 3.10 or later. The catalogue, bilinear reductions and restriction checks fetch the pinned Lille files. The scalar checker, cyclic rank check and count calculator run offline.

```sh
cd matrix-multiplication
python3 -B commutative.py 2 3 4 5 6 7 8
python3 -B scalar_reductions.py 3 4 5 --gates 2 3 4
python3 -B check.py
python3 -B catalogue.py
python3 -B reductions.py
python3 -B restrict.py --compress 5
python3 -B counts.py 3 4 5 9 16 25
python3 -B paired_sections.py
python3 -B translated_differences.py
python3 -B translation_modes.py
python3 -B orbit_match.py 3 4 5 6 7 8
python3 -B curve_corrections.py 4 4
python3 -B orbit_powers.py --levels 2 --inner 4
python3 -B tile_basis.py --search
python3 -B square_orientation.py 4 4 --tile-basis
python3 -B square_orientation.py 5 5 --flips
```

The exact LITA-32 checker additionally requires NumPy and a C++17 compiler supporting 128-bit integers. Run these in the same directory. The checker fetches the pinned archive.

```sh
python3 -B retained.py
python3 -B oriented_leaf.py
python3 -B transpose_panels.py
python3 -B traffic.py
python3 -B balance_check.py
python3 -B counts.py 64 512 1024 2048 4096 8192 16384
```

The native comparison needs macOS with Metal, the Xcode command line tools, NumPy and PyTorch. The optional full 4,096 run allocates about 9 GiB in GPU buffers. The driver writes results before returning a nonzero exit code on a failed accuracy check.

```sh
python3 -B metal_compare.py --output native-metal.json
python3 -B metal_compare.py --full-4096 --output full-4096.json
python3 -B matched.py --rounds 8 --output matched-timings.json
```

The hardware runs used PyTorch 2.12.1 with MPS on macOS 26.4.1. The orbit benchmark also requires NumPy and runs the SHA-256-pinned upstream LITA Python generator during setup. Run from the same directory.

```sh
python3 -B orbit_bench.py --output orbit-bench.json
python3 -B gpu_tiles.py --strategy tiles --sizes 256 512 1024 2048 --rounds 12
python3 -B gpu_tiles.py --strategy gauss --sizes 256 512 1024 2048 --rounds 12
python3 -B gpu_tiles.py --strategy hybrid --sizes 1024 2048 --rounds 12
```
