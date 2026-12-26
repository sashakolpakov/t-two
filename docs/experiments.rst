GPU experiments on Apple M5 and RTX A6000
===========================================

The :download:`paper <../manuscript/harmonic.pdf>` compares two ways
to reduce the work of a matrix product. Sections 20.20–20.21 time the
selected weighted grid against fused Strassen and direct multiplication.
Section 18 tests how much the block pattern saves against two-strip
Strassen and against a method that already skips the zeros.

.. contents:: In this guide
   :local:
   :depth: 1

.. _fresh-grid:

How did the selected grids perform on fresh inputs?
---------------------------------------------------

The grid beat fused Strassen in all 36 paired rounds and lost to
direct multiplication in all 36. Both clocks agreed. On the RTX A6000,
median GPU savings against Strassen were **60.88% at 16,384**,
**57.27% at 20,480** and **32.88% at 32,768**. In the separate direct
comparisons the grid took **5.12×, 4.30× and 7.19×** as long, respectively.

* The two dense orders use :ref:`grouped prefixes <dense-prefix>` and
  leaf sides 8 and 10. The controls are fused depth-eleven Strassen
  and a single cuBLAS call.
* The :ref:`16-group sparse cycle <tiled-cycle>` at 32,768 uses
  cache tiling with block side 2,048. The controls are fused depth-eight
  Strassen and batched products along the 64 admissible paths.

In each case the signed depth minimizes the counted arithmetic.
A schedule optimized for elapsed time can choose a different depth.
Each control has its own timed grid calls on the same input bytes.

.. confirmation-results::

Times are separate medians. Within each round we divide the grid time
by the control time. Time saved is 100 times the median of one minus
that ratio. Negative values indicate a slower grid. Operation counts
include multiplications, additions, subtractions and scales. Each
error column gives the maximum relative Frobenius error against a
full FP64 reference over the inputs shown. In all three products the
grid gave smaller errors than fused Strassen and larger errors than
direct multiplication.

We fixed both schedules before using seeds 64001, 64002 and 64003.
At 32,768 the seeds also change three index permutations while
preserving 32 occupied blocks per input and 48 output blocks. Each
method ran twice before timing. Each input provided four timed rounds
per control, reversing method order between adjacent rounds in each
pair. The first and third inputs used the Strassen comparison first.
The second used the direct comparison first. These **72 rounds** measure
three inputs per order. The random streams overlap across orders.

Card 0 ran 16,384 and the cycle. Card 1 ran 20,480. The two dense jobs
overlapped on separate cards. Timing covers a resident FP32 product
with TF32 disabled, including the input maps and output recovery. The
wall clock includes host submission and synchronization. Both clocks
exclude planning, construction, upload, warm-ups and validation. For
example, building the grid program at 16,384 took 368 seconds before
the timed calls. These results describe repeated use of a prepared
program on two cards and one sparse support family.

* Download the :download:`six summaries <../matrix-multiplication/networks/bridge/grid/leaf10/confirm.csv>`,
  :download:`results by input <../matrix-multiplication/networks/bridge/grid/leaf10/confirm-seeds.csv>` and
  :download:`72 individual rounds <../matrix-multiplication/networks/bridge/grid/leaf10/confirm-rounds.csv>`.
* Inspect the records for :download:`16,384 <../matrix-multiplication/networks/bridge/grid/leaf10/confirm-16384.json>`,
  :download:`20,480 <../matrix-multiplication/networks/bridge/grid/leaf10/confirm-20480.json>` and
  :download:`32,768 <../matrix-multiplication/networks/bridge/grid/leaf10/confirm-32768.json>`.
* Read the `setup times, memory and execution-order checks <https://github.com/sashakolpakov/t-two/blob/main/matrix-multiplication/networks/bridge/grid/leaf10/confirmation.md>`__.
* :ref:`Verify or repeat the trials <verify-confirm>` with the standalone package.

A separate :download:`SSH replay of the packaged cycle <../matrix-multiplication/networks/repro/runs/confirm-ssh/confirm.csv>`
reused all three inputs on card 0. Against fused Strassen the grid
took 355.50 versus 529.75 ms, winning 12/12 and saving 32.90% GPU
time and 32.92% wall time. Direct paths won 12/12 at 49.75 ms against
356.29 ms for the grid, a paired ratio of 7.17×. This checks the
package on the same inputs. It contributes no rounds to the table.

.. _latest-hs2:

How much do the dense and masked products save against HS2?
-----------------------------------------------------------

The :download:`complete two-method sessions <../matrix-multiplication/networks/repro/runs/latest-hs2.csv>`
compare every product with **HS2**, the dense two-strip Strassen
schedule. **D2** uses the cyclic order-20 LITA formula for dense
products. **Packed** uses the recovered circuits for the
:ref:`ten-block masks <hexagon-masks>`. In the table, “Tri” means
block tridiagonal and “upper” means block upper triangular.

.. hs2-results::

D2 saved 8.62% on the M5 at order 10,240. On the A6000 it took
5.93% longer at that order and saved 9.94% at 20,480. With a
tridiagonal left factor and upper triangular right factor, the
packed circuit saved 76.37% and 75.96% at 10,240 on M5 and A6000
respectively, and 77.21% at 20,480 on A6000. Most of that saving
comes from skipping zero blocks. See the :ref:`separate path controls
<hexagon-masks>` for the contribution of replacing groups of eight
products by seven.

Each input supplied eight balanced rounds. The dense M5 test uses
three inputs. The other tests use two each. Error is the candidate's
largest relative Frobenius error against the FP64 product. See
:ref:`how to reproduce Section 18 <verify-hs2>` for all twelve rows.
The :ref:`weighted grids <fresh-grid>` use different circuits and inputs.

Earlier trials and source records
----------------------------------

The :download:`short paper <../manuscript/labels.pdf>` appeared as
`Hexagon v3 <https://hexagonmath.org/2612.05811v3>`__.
Its 24.17% arithmetic guarantee concerns the six-coordinate formula.
In those original dense trials D2 saved 10.83% over HS2 at 10,240
on the M5 within a 1,993.25 MiB pool. On an RTX A6000 at 40,960 it
saved 19.47% against HS2 and 35.05% against direct cuBLAS in a
31.14 GiB pool. The :ref:`24.73% bound <weighted-guarantee>`
concerns the weighted circuit.

The :download:`offline report by order <../matrix-multiplication/networks/orders/all-orders.html>`
covers 38 measured orders. **Fresh seeds** contains the six main grid
comparisons. **Carrier sweep** keeps earlier schedules separate.
Download the
:download:`timing table <../matrix-multiplication/networks/orders/timings.csv>`
and :download:`block-sparse operation counts <../matrix-multiplication/networks/orders/cycle-costs.csv>`
for analysis.

The :download:`two-method viewer <../matrix-multiplication/networks/paired-products.html>`
shows the original 424 paired rounds from 26 comparisons. There are eight
rounds per input. The repeated calls measure timing variation on
the same arrays. The
:download:`summary table <../matrix-multiplication/networks/paired-products.csv>`
has one row per comparison.

How the measured calls compare
-------------------------------

A useful comparison pays for the entire resident FP32 product. Each
method starts from the original matrices and returns the full output.
We include input maps, multiplication and output recovery. Input
generation, compilation, initial transfers and the FP64 check stay
outside the clocks. Submission and synchronization count toward wall
time. Each comparison uses the same device, input and round.

**D2** is the cyclic schedule for the order-20 LITA product.
**HS2** is two-strip Strassen. The direct library control passes the whole
matrix pair directly to Metal Performance Shaders (MPS) or cuBLAS.
See :ref:`hexagon-masks` for the large masked products and
:ref:`mean-change` for the separate accuracy study.

What the two schedules store
-----------------------------

At order 10,240 on the Apple M5, the suffix 2 denotes the requested
loop unroll factor.

* **D2** keeps 127 shared blocks per input and rebuilds the other 360
  within each batch of the cyclic LITA schedule.
* **HS2** takes three outer Strassen steps. It keeps the full packed
  right operand of an outer group and processes two 640-row strips of
  the left operand and output.

Both use the same register multiplication kernel, including an inner
Strassen step. The 1,975 MiB D2 storage calculation counts its own
buffers. The 1,993.25 MiB measured pool accommodates either program.
System, compiler and verification memory are additional.

.. _m5-two:

Repeating the original two-method experiment
--------------------------------------------

At 10,240 we repeated the original Apple M5 plan. Each replay
kept all three input pairs, source files, shaders, buffers, warmups and
method order fixed. Each input gives four pairs of rounds. Within each
pair the two programs exchange places. D2 won 23 of 24 GPU rounds
in the first replay, 17 in the second and 24 in the standalone package
check. Each session matched all six original output hashes.

.. list-table:: Original and repeated D2 versus HS2 at 10,240
   :header-rows: 1

   * - Session
     - D2 GPU
     - HS2 GPU
     - GPU saved
     - Wall saved
   * - :download:`Original <../matrix-multiplication/confirmation-trials/summary.csv>`
     - 962.51 ms
     - 1,079.12 ms
     - **10.83%**
     - 10.59%
   * - :download:`Repeat <../matrix-multiplication/networks/hexagon-replay/summary.csv>`
     - 745.69 ms
     - 827.93 ms
     - **9.79%**
     - 9.65%
   * - :download:`Second replay <../matrix-multiplication/networks/repeat-hs2/summary.csv>`
     - 671.14 ms
     - 709.61 ms
     - **4.15%**
     - 4.12%
   * - :download:`Package check <../matrix-multiplication/networks/repro/runs/package.csv>`
     - 768.42 ms
     - 823.74 ms
     - **8.62%**
     - 8.67%

For every round compute :math:`100(1-t_{D2}/t_{HS2})`, then report
the median over rounds. Individual method times are separate medians.
The GPU savings were 10.23%, 11.60% and 6.80% by input in the first
replay, then −3.17%, 6.69% and 6.38% in the second. The four sessions
share three distinct input pairs. Absolute times varied substantially.

.. _cuda-two:

Changing the means in a dense product
-------------------------------------

On RTX A6000 card 0 we tested each dense candidate against two-strip
Strassen in a dedicated two-method session. We used seeds 20261222 and 20261223,
one warmup per method and four pairs of reversed rounds per input.
The CUDA controls used the same frozen programs as the original
trials, with TF32 off. Relative errors are maxima over the two
inputs, measured against the full FP64 result.

.. list-table:: Original two-method comparisons on centered Gaussian inputs
   :header-rows: 1

   * - Order
     - Candidate
     - GPU ms
     - HS2 ms
     - GPU saved
     - Wall saved
     - GPU wins
     - Error
   * - 10,240
     - :download:`D2 <../matrix-multiplication/networks/d2-pairs-10240-a6000.json>`
     - 94.02
     - 88.42
     - −5.82%
     - −5.78%
     - 0/16
     - 2.48 × 10⁻⁵
   * - 20,480
     - :download:`D2 <../matrix-multiplication/networks/d2-pairs-20480-a6000.json>`
     - 567.86
     - 629.71
     - 9.83%
     - 9.83%
     - 16/16
     - 3.49 × 10⁻⁵
   * - 20,480
     - :download:`Fused <../matrix-multiplication/networks/fused-pairs-a6000.json>`
     - 588.05
     - 631.47
     - 6.62%
     - 6.62%
     - 16/16
     - 2.33 × 10⁻⁵

At 20,480 the :ref:`fused change of means <mean-change>` saved
41.81 ms per round against HS2 by paired GPU medians. Both sessions
used the same input bytes. The transformation cut D2's relative
error by 33.33% and 33.24% on the two inputs. For a target of
:math:`3\times10^{-5}`, the fused results qualify and D2 misses
on both. HS2 gave smaller errors, at most :math:`7.26\times10^{-6}`.

All input and output transformations enter the time. Keeping the two extra FP32
inputs takes 3.125 GiB beyond the 7.79 GiB common plan. The reference
and library workspace need additional memory.

.. _hexagon-masks:

Changing the masks at the same orders
-------------------------------------

Split each side into ten blocks. Use a tridiagonal left factor and
choose a dense, upper triangular or tridiagonal right factor. With
blocks of side 1,024 the full order is 10,240. With blocks of side
2,048 the order is 20,480. Five batches each produce two complete
block rows. No output accumulation crosses a batch boundary.

.. list-table:: Paths and signed products at outer order ten
   :header-rows: 1

   * - Right mask
     - Admissible paths
     - Cubes replaced
     - Packed products
   * - Dense
     - 280
     - 25
     - 255
   * - Upper triangular
     - 154
     - 10
     - 144
   * - Tridiagonal
     - 80
     - 5
     - 75

The original masked experiments used the Apple M5 and RTX A6000 card 1.
Each two-method session compares the packed circuit with a single
control. Both programs see identical masked arrays. HS2 is the original
dense two-strip Strassen schedule, including the work on zero blocks.
In a separate two-method session, the path batch uses the same masks and
batch boundaries as the circuit. This comparison measures the added
effect of replacing eight products with seven after skipping zeros.

The input seeds are 20261222 and 20261223. Zeroing the forbidden blocks
changes the inputs from the original dense tests. Each session has eight
rounds per input. The two programs exchange places within each of four
pairs of rounds. The :ref:`smaller circuit tests <block-results>` also compare
both methods with a direct library call.

At 10,240 with an upper triangular right factor, the circuit saved
**2.30% on M5 and 2.86% on A6000** against a batch of all 154 paths.
It won 10 and 16 of 16 GPU rounds, respectively. The large HS2
difference mainly comes from exploiting the sparsity.

At 20,480 on A6000, the packed circuit beat the admissible paths in
**all 48 rounds on both clocks**. With a dense right factor, it
saved 5.82% of GPU time over the 280 paths, a paired median of
15.71 ms. The savings were 4.04% against 154 paths for upper triangular
and 3.89% against 80 paths for tridiagonal. For each mask the paths
produced a smaller relative error than the circuit.

Choose a clock and a control for the original sessions. For the
current HS2 numbers see :ref:`Section 18 <latest-hs2>`.
Times are medians across the two inputs.
Savings use the median percentage within a round. A negative value means
the packed circuit took longer. Error is its largest relative Frobenius
error against the full FP64 product.

.. masked-results::

The :download:`per-input results <../matrix-multiplication/networks/masked-pairs.csv>`
include both error norms and both clocks. The
:ref:`arithmetic estimates <hexagon-arithmetic>` use six-coordinate
circuits inside the tiles. The GPU runs use library leaves.

.. _dense-pairs:

When all nine blocks are dense
-------------------------------

At order 3,072 the :doc:`recovered formulas <networks>` have 25 and
23 block products of side 1,024, respectively. The comparator uses
seven products of side 1,536. Time each formula alone against that
single Strassen level. Use the two inputs from the dense sweep and
the four pairs of reversed rounds for each input. HS2 is a different
implementation for the larger orders.

.. list-table:: Order 3,072, separate two-method sessions
   :header-rows: 1

   * - Device
     - Formula
     - GPU ms
     - Strassen ms
     - GPU saved
     - Wall saved
     - GPU wins
   * - M5
     - Tetrahedron
     - 34.095
     - 21.799
     - −54.01%
     - −53.11%
     - 0/16
   * - M5
     - BILR
     - 22.857
     - 21.271
     - −10.59%
     - −10.25%
     - 1/16
   * - A6000
     - Tetrahedron
     - 5.216
     - 3.057
     - −71.54%
     - −71.05%
     - 0/16
   * - A6000
     - BILR
     - 3.518
     - 3.047
     - −16.24%
     - −16.09%
     - 0/16

The tetrahedron traded substantial extra time for a lower maximum
relative Frobenius error. On both the
:download:`M5 <../matrix-multiplication/networks/dense-pairs-m5.json>`
and the :download:`A6000 <../matrix-multiplication/networks/dense-pairs-a6000.json>`
the maxima were :math:`1.16\times10^{-6}` for the tetrahedron,
:math:`1.41\times10^{-6}` for Strassen and :math:`1.57\times10^{-6}`
for the signed BILR circuit. Neither recovered dense formula reduced
the median time.

.. _m5-replay:

A direct comparison with MPS
-----------------------------

The :download:`three-way M5 replay <../matrix-multiplication/networks/live-m5.json>`
used the same three input pairs as the two-way experiment below. Every
method ran once in each of six shuffled permutations per input. D2
finished ahead of direct MPS in **18 of 18 rounds** on both clocks.
It saved **40.15% of GPU time** and **40.08% of wall time**. The median
within-round GPU difference was 479.43 ms.

.. list-table:: Order 10,240 on one M5, three input pairs and 18 rounds
   :header-rows: 1

   * - Method
     - Median GPU ms
     - Median wall ms
     - Max. relative error
   * - D2
     - 700.74
     - 704.96
     - 3.53 × 10⁻⁵
   * - HS2
     - 777.62
     - 780.92
     - 7.29 × 10⁻⁶
   * - MPS
     - 1,198.90
     - 1,204.56
     - 1.81 × 10⁻⁶

D2 beat HS2 in **9 of 18 rounds**, saving 0.64% of GPU time and 0.62%
of wall time by paired medians. The separate medians in the table
can give a misleading impression of that gap. Times rose across the
three seeds in execution order. D2's paired GPU savings over HS2 by
seed were −1.70%, 4.84% and 6.44%. This replay gives little evidence
of a consistent advantage over HS2. See the :download:`M5 protocol <../matrix-multiplication/networks/structured-metal.md>`
and :download:`M5 summary <../matrix-multiplication/networks/m5-summary.csv>`.

How to recover the original 10.83%
-----------------------------------

From ``matrix-multiplication/`` run this example with Python. It reads
only the three confirmation records. The full checker in
:doc:`verification` also compares input, kernel and plan hashes.

.. code-block:: python

   from pathlib import Path
   import json
   from statistics import median

   pairs = []
   for seed in (20261222, 20261223, 20261224):
       path = Path("confirmation-trials") / f"confirmation-10240-{seed}.json"
       times = json.loads(path.read_text())["samples_ms"]
       pairs.extend(zip(times["d2"], times["hs2"], strict=True))
   assert len(pairs) == 24
   saved = median(1 - d / h for d, h in pairs)
   print(f"{100 * saved:.2f}% saved, {sum(d < h for d, h in pairs)}/24 wins")

Expected output is ``10.83% saved, 23/24 wins``. Replace ``samples_ms``
with ``submit_ms`` for wall time. Dividing the two separate medians
discards the pairing and gives a different number.

.. csv-table:: Fresh input pairs and pooled statistics
   :file: ../matrix-multiplication/confirmation-trials/summary.csv
   :header-rows: 1

What each record establishes
-----------------------------

``order`` and ``warmup_order``
   Each method warms up once. The two methods swap positions within
   each pair of rounds. Each runs first four times per input.

``samples_ms`` and ``submit_ms``
   GPU timestamps cover the execution of the product, including packing
   and reconstruction. Wall time runs from command buffer creation
   through completion. Compilation, input generation and checking occur
   outside both clocks.

``inputs``, ``sources``, ``shaders`` and ``plan_sha256``
   These identify the input bytes, source files, generated Metal and
   execution plan. The checker compares the two shaders with the
   development versions frozen before confirmation.

``errors`` and ``warmup_hashes``
   The untimed replay must match the warmup byte for byte. Compare every
   entry to FP64 using panels of up to 256 rows and 512 columns with the
   full inner dimension. The relative Frobenius error must be below
   :math:`2\cdot10^{-4}`. The largest D2 error was almost five times
   the largest HS2 error. The check applies to the tested inputs.

``vm_samples``
   System memory pressure rose in the first and third trials. Both
   remain in the table. There are three independent input pairs and
   eight repeated rounds per pair. The sample contains no other device.

Repeat the tests on a Mac
-------------------------

Use an Apple M5 with Metal, the Xcode command-line tools and the
environment from :doc:`verification`. Leave several GiB free for
validation and temporary files. Start at the root of the checkout.
Keep the original confirmation records in place.

.. code-block:: bash

   cd matrix-multiplication/networks
   out=$(mktemp -d)
   python -B hexagon_replay.py --replay "$out/original"
   python -B hexagon_masks_metal.py --run "$out/masks"
   python -B hexagon_paths_metal.py --run "$out/paths"
   python -B live_metal.py --check-plan
   python -B live_metal.py --output "$out/mps.json"

The first three scripts run the two-method experiments. The last script
checks the frozen plans and adds direct MPS. Each seed draws standard
normal FP32 panels of 128 rows with NumPy's default generator, first
all of A, then all of B. A different device or NumPy build can produce
different hashes. The times can change even on the same machine.

.. _cuda-operation-counts:

CUDA arithmetic and the cost of moving blocks
---------------------------------------------

The CUDA experiment keeps the two outer schedules. It uses row-major
FP32 maps and batched cuBLAS in place of the Metal leaves. A third
method calls cuBLAS directly. TF32 is disabled for all three methods.
Each input pair sees all six method orders once. Repeated calls on
the same matrices measure timing variability. They do not give us
additional independent input pairs.

**Arithmetic.** Put :math:`m=n/20` and :math:`h=n/8`. Count one
operation per binary addition, subtraction or multiplication. A length
:math:`k` dot product costs :math:`2k-1`. Signs and copies are free.
The :download:`source counter <../matrix-multiplication/networks/repro/counts.py>`
prices each map on every active thread and checks the frozen source and
plan hashes. D2 spends 34,111 operations per block position on the maps.
HS2 spends 930 packing and 744 assembling in full-block units. Both
half-height strips share the packed right operands.

.. math::

   C_D &= [3990(2m-1)+34111]m^2,\\
   C_H &= [343(2h-1)+1674]h^2,\\
   (C_H-C_D)/C_H &= (2191n-348836)/(8575n+133100).

The :download:`full counts <../matrix-multiplication/networks/repro/counts.csv>`
give savings of 25.12%, 25.33%, 25.41% and 25.44% in order of increasing
size. These are algorithmic operations at fixed depths. The weighted
24.73% theorem uses a different circuit and a larger class of controls.

**Elapsed time.** A :download:`two-method repeat <../matrix-multiplication/networks/repeat-hs2/summary.csv>`
gave −5.99% at 10,240 and +9.85% at 20,480. The loss at 10,240
persisted at −5.91% after :download:`six warm-ups <../matrix-multiplication/networks/repeat-hs2/warmups.csv>`
per method. In a separate :download:`Gaussian stage profile <../matrix-multiplication/networks/repeat-hs2/stages.csv>`
the extra maps cost 23.35 ms and the products saved 17.87 ms at
10,240. At 20,480 the maps cost an extra 89.88 ms while the products
saved 151.64 ms. Doubling the order multiplies map work by four
and the leading product work by eight.

An independent :ref:`SSH run of the package <single-file>` gave −5.93%
at 10,240 (0/16 wins) and +9.94% at 20,480 (16/16 wins). The input
hashes, method orders and error measurements matched the two-method
repeat.

**Three-way sweep.** Select device, input and clock in the
:download:`offline CUDA comparison <../matrix-multiplication/networks/cuda-crossover.html>`.

.. list-table:: Original RTX A6000 sweep, paired GPU time saved by D2
   :header-rows: 1

   * - Order
     - vs HS2
     - vs cuBLAS
     - First of three
   * - 10,240
     - −5.78% to −5.59%
     - −4.38% to −3.98%
     - 0/36
   * - 20,480
     - 9.90% to 10.05%
     - 23.38% to 23.62%
     - 12/12
   * - 30,720
     - 15.41% to 15.90%
     - 31.15% to 31.42%
     - 12/12
   * - 40,960
     - 19.47%
     - 35.05%
     - 6/6

Ranges are the medians on the two tested cards. At 10,240 each card
ran three input pairs. Each larger order used one pair per card,
with only one card at 40,960. The original sweep skipped the intermediate
orders. In a separate trial against HS2, D2 took 5.53% longer at
:download:`11,520 <../matrix-multiplication/networks/crossover/d2-pairs-11520-a6000.json>`.
It saved 11.64% at
:download:`12,800 <../matrix-multiplication/networks/crossover/d2-pairs-12800-a6000.json>`,
8.22% at :download:`15,360 <../matrix-multiplication/networks/crossover/d2-pairs-15360-a6000.json>`
and 11.48% at :download:`17,920 <../matrix-multiplication/networks/crossover/d2-pairs-17920-a6000.json>`.
At each order the same method won all 16 GPU rounds. The Strassen
depth and strip count stayed fixed. D2 had larger errors throughout.

At 40,960 the GPU medians were **4.014 s for D2**, 4.993 s for HS2
and 6.181 s for direct cuBLAS. Subtracting each pair of times before
taking the median gives 0.972 s saved over HS2 and 2.167 s over cuBLAS.
The shared buffer pool occupied about 31 GiB. Relative Frobenius errors
were :math:`4.91\cdot10^{-5}`, :math:`1.03\cdot10^{-5}` and
:math:`2.56\cdot10^{-6}`, respectively. An application with a tighter
error budget may favor a slower method.

A separate :download:`block-sparse experiment <../matrix-multiplication/networks/sparse/variants.csv>`
kept only nonzero blocks on both sides. Its control already skipped
all absent paths. At order 49,152 with blocks of side 3,072, the
one-level circuit saved 1.54% and the fused two-level circuit saved
5.25% of GPU time. At order 65,536 with blocks of side 4,096, the
two-level method saved 23.37% of arithmetic and 12.05% of GPU time,
using 21.44 GiB of additional workspace. At order 36,864
with blocks of side 2,304, the same two-level method lost 16.37%.
The :download:`interactive comparison <../matrix-multiplication/networks/sparse/comparison.html>`
shows both clocks at all 14 sampled widths. At width 2,560 two levels
saved 0.94%, then lost 18.31% at 2,688. At width 2,816 one level
saved 0.89% and two lost 8.48%.

The arithmetic count for D2 inside sparse blocks includes any
remainder after taking a leading square of side divisible by 20.
At block width 2,048, it saves 48.50% against direct paths. This
schedule has no GPU timing in these experiments. The one-level
circuit timed at that width saves 12.45% of arithmetic.

For two irregular scalar masks at order 8,192, each with six
entries per input row, the exact bilinear rank is 294,912. Every
path product is needed in the count. Section 20.9 of the
:download:`paper <../manuscript/harmonic.pdf>` proves the bound.
Reusing the index structure for 32 changing value pairs saved
23.40% and 24.69% of wall time against fresh CuPy calls, including
one plan construction.

.. _selected-grids:

Which timings follow the selection rule?
-----------------------------------------

The :download:`paper, Sections 20.12–20.21 <../manuscript/harmonic.pdf>` identifies
the carrier by the selected blocks, signed forms, coefficients, point
products and recursion. Reuse and batching preserve these choices.
The older D2, HS2 and signed measurements serve as controls. The three
ten-block masks use the optimal 25, 10 and 5 disjoint cubes in the
specified library. Their inner products are whole-block library calls.
They establish the benefit of that packing alone.

The :download:`shared-grid measurements <../matrix-multiplication/networks/bridge/grid/summary.csv>`
use block side 2,048 and the ratio of distinct blocks to paths. For
one dense block the ratio is 3. For the 16-group cycle it is 7/4.
Both cases select digit length 16, weight parameter 3 and leaf side 4.
The selected circuit uses 23.41% and 25.97% fewer operations than
eight shared signed levels respectively. In the original CUDA tests
the grid took 61.70% and 44.96% longer. Direct paths are faster still. The same selected grid took
162.94 ms at dense order 2,048 on the M5 against 6.15 ms for direct MPS.

The dense finite selector at 10,240 requires one uncut grid of digit
length 32, weight parameter 5 and leaf side 5.
The :download:`selected timing <../matrix-multiplication/networks/bridge/grid/selected-10240.csv>`
gave 1,573.46 ms against 2,092.11 ms for ten signed levels. It saved
28.35% of arithmetic, 24.79% of GPU time and 24.81% of wall time,
winning all eight GPU rounds. The control attains the arithmetic
reference. Three-level HS2 was much faster in a separate experiment.
The 173-second host plan build is excluded from the paired times.
A binary split above
seven grids of digit length 16 passes the percentage bound but fails
the selection rule. Its timing is excluded.

.. _carrier-sweep:

Does sharing change the conclusion?
-----------------------------------

The :download:`CUDA schedule comparisons <../matrix-multiplication/networks/bridge/grid/sweep.csv>`
give each side a chance to reuse intermediate results on chip. The
weighted join forms both operands in registers. On the cycle it keeps
the unfinished diagonal sums until the adjacent path arrives. At
width 2,048 the grid saves 3.66% of GPU time on one block and
3.34% on the cycle against the original eight-level code. The fused
signed implementation keeps the final split on chip and can regroup
the preceding passes. In separate pairs against that implementation,
the savings were −71.94% and −90.33%. Direct evaluation wins by a
wide margin on both supports.
The :download:`source counts <../matrix-multiplication/networks/bridge/grid/access.csv>` track
FP32 data array references separately from arithmetic. On the cycle
the grid references 1.99 times as many bytes as the fused tree.
In a :download:`separate event profile <../matrix-multiplication/networks/bridge/grid/stages-16.json>`
its joins, products and path sums took 563.23 ms, more than the
entire fused signed program at 530.02 ms. The first projection
added 208.51 ms. These are separate medians over eight trials.

The :download:`shared projection pairs <../matrix-multiplication/networks/bridge/grid/traffic/cycle-pairs.csv>`
keep the two missing test digits in one CUDA thread block. It computes
both signed sums before the point products leave shared memory.
The input maps also bypass intermediate signed copies. At the same
25.97% arithmetic saving, the grid took **483.34 ms against 529.63 ms**
for fused depth eight, winning all eight rounds by 8.30% to 9.31%.
The paired median saving was **8.76%**. Against the earlier grid it
saved 52.07%, with bitwise agreement on both seeds. The pilot used
the first seed. Direct paths took 52.93 ms against 483.28 ms in a
separate pair. These comparisons exclude the one-time plan build.

.. _tiled-cycle:

How did cache tiling change the earlier cycle timings?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

At order 32,768, the same selected grid still uses 329,936,104,704
scalar operations against 445,687,890,944 for fused shared Strassen.
The 16-group cycle has 32 occupied blocks per input, each of side
2,048. Both methods evaluate all 64 supported paths and recover 48
output blocks on the RTX A6000.

The :download:`cache tiling tests <../matrix-multiplication/networks/bridge/grid/traffic/tiled-pairs.csv>`
keep the same grid and group neighboring prefixes in batches of 81.
Each projected input omits one prefix digit, so at most 27 distinct
addresses occur for that input and suffix within a batch.
The implementation also groups input and output rows with common
sources and keeps private recovery values in registers.
All outputs matched the previous grid bit for bit on both seeds.
Each control ran in its own comparison, with four balanced rounds
on seed 20261222, used for tuning, and four on seed 20261223.

.. tiled-results::

The two times in each row are separate medians of
resident FP32 products, including the input maps and output recovery.
The saving is the median of the eight within-round percentages.
The range shows the smallest and largest of those percentages.
Setup, validation and counter collection are outside the timers.

The tiled grid saved 26.00% against the preceding projection on these
two inputs. The :download:`stage timings <../matrix-multiplication/networks/bridge/grid/traffic/tiled-stages.csv>`
show gains in all three stages. The :ref:`main comparison <fresh-grid>`
uses three other inputs, with a new set of permutations for each.
Use :ref:`the archived trials <original-tiled>` to repeat the diagnostics.

Dense orders and the M5 trial
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

At each of six dense orders from 8,192 through 20,480 the selector
chooses a single grid of digit length 32 and weight 5. Streaming by
the first digit keeps the same weighted circuit in both pairs. In this
sweep the grid at 10,240 saved 21.69% against the original ten-level
implementation and took 50.84% longer against the fused implementation.
The arithmetic tree and the 28.35% operation saving stayed fixed.
At 16,384 the grid used 29.33% fewer operations and beat both
implementations of the eleven-level signed tree. It saved 54.25%
against the original and 20.20% against the fused version, winning
eight of eight rounds in each experiment. At 20,480 the corresponding
savings were 52.01% and 7.99%, again with eight wins against each.
Open **Carrier sweep**
in the offline report to compare orders.

The :download:`paired M5 comparisons <../matrix-multiplication/networks/bridge/grid/m5/shuffle.csv>`
at 2,048 isolate the effect of joining in registers. Fusing W16 saved
39.00% against the original W16 in eight wins with identical outputs.
Against direct MPS it took 19.73 times as long.

.. _dense-prefix:

Why did the dense margin shrink at 20,480?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In the first implementation the point-product kernel grew from
2499.63 to 5028.96 ms. That is a factor of 2.01 against 1.60 for the
other stages together. The 8 × 8 leaf filled all 64 accumulator
positions. At 10 × 10 just 100 of 128 positions contributed. Every
product was also written to device memory and read back for the
first projection.

With the same selected grid, each CUDA block now visits a square
of 34 × 34 suffixes, keeping the column sums in registers and the
current rows in shared memory. Grouping independent prefixes into
cubes of side eight brings repeated uses of inputs closer together.
Each projection keeps its original signed terms and order. The
global product stores and projection reads removed together account
for 36.92% of logical FP32 traffic.

.. list-table:: Products and first projection in milliseconds
   :header-rows: 1

   * - Order
     - Original
     - Fused
     - Fused and grouped
   * - 16,384
     - 3201.16
     - 1612.40
     - 1276.36
   * - 20,480
     - 6130.39
     - 2641.86
     - 2330.43

The :download:`stage medians <../matrix-multiplication/networks/bridge/grid/leaf10/prefix-stages.csv>`
use two instrumented calls per schedule on the tuning input. The
first change combines fusion, vector loads and a new arrangement of
CUDA threads. Only the last two columns hold the kernel fixed and
vary the prefix order. The :ref:`hardware counters <traffic-calibration>`
cover the earlier dense implementation.

The :download:`original whole-product pairs <../matrix-multiplication/networks/bridge/grid/leaf10/prefix.csv>`
used four rounds on the tuning input 20261222 and four on 20261223.
Each method reproduced its own output hashes from the original sweep.
These pairs measured the grouped grid against fused depth-eleven
Strassen only. Use :ref:`the prefix suite <original-prefix>` for those
two inputs or :ref:`the main series <fresh-grid>` for three new inputs
and a separate direct cuBLAS comparison at each order.

Running the selected grids
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`portable selected-grid package <../matrix-multiplication/networks/bridge/selected-grids.pyz>`
contains all 42 selected-grid comparisons. Use ``python3 -B -S selected-grids.pyz``
to audit them offline. For a live CUDA trial the same file accepts
``--run dense --output new-dense`` on a local or remote host with CuPy.
Use ``--run m5 --output new-m5`` on a Mac with NumPy and developer tools.
Use ``--run confirm --output new-comparisons`` for all 72 rounds or
``--run prefix --orders 16384 20480 --output new-prefix`` for the
earlier dense timings and stage diagnostics. Other comparisons accept ``--run m5-shuffle``,
``--run joins``, ``--run joins-cycle``, ``--run projection``, ``--run tiled``
or ``--run sweep --orders 10240 20480`` with a fresh output directory.
The full sweep uses seven orders.

Run these offline checks from ``matrix-multiplication/networks/`` in
the checkout. The last command times the selected dense grid on CUDA
with CuPy and NumPy. Use a fresh directory for each run.

.. code-block:: sh

   python3 -B -S bridge/audit_masks.py
   python3 -B -S bridge/verify.py
   python3 -B -S bridge/grid/replay.py
   python3 -B -S bridge/grid/m5/audit_w16.py
   python3 -B -S bridge/grid/m5/audit_shuffle.py
   python3 -B -S bridge/grid/sweep.py
   python3 -B -S bridge/grid/leaf10/confirmation.py
   python3 -B -S bridge/grid/leaf10/check.py
   python3 -B -S bridge/grid/access.py
   python3 -B -S bridge/grid/stages.py
   python3 -B bridge/grid/replay.py --run dense --output new-dense

.. _traffic-calibration:

Calibrating arithmetic and memory costs
----------------------------------------

On the A6000, one CUPTI user range collects DRAM reads and writes
and L2 traffic over a full resident product. Timing runs separately,
with the counters off. Input and output hashes must match the earlier
FP64-checked trials. See the :download:`measurements <../matrix-multiplication/networks/bridge/grid/traffic/observations.csv>`
or select an order in the offline report.

On the cycle, the grid with register joins read 465.55 GiB and wrote 167.12 GiB.
The fused signed tree read 168.65 GiB and wrote 165.98 GiB. The grid
moved 1.891 times the DRAM bytes and took 1.903 times as long. Its
arithmetic saving of 25.97% survives both scheduling changes.

The :download:`fits <../matrix-multiplication/networks/bridge/grid/traffic/scores.csv>`
minimize squared fractional timing errors on 27 schedules. Each of
eight folds withholds every implementation at one order. The
:download:`winner tests <../matrix-multiplication/networks/bridge/grid/traffic/predictions.csv>`
compare the two predicted times with the winner of the measured pair.
The DRAM fit assigns zero weight to arithmetic in every fold and
1.506 ps per measured byte on the full data. It picks 18 of 20
winners and has 7.40% relative RMS time error. This test supplies
traffic for the omitted order. The :download:`pre-run estimate <../matrix-multiplication/networks/bridge/grid/traffic/projected.csv>`
uses the source count and a separate conversion learned on other
orders for each schedule family. It also picks 18 winners, with
11.90% error. On the cycle, pre-run prediction gives 43.21% longer
for the fused grid against the observed 90.33%.
At 2,048 the banded grid has fewer operations and fewer DRAM bytes yet
takes longer than staged Strassen. No positive price on those two
quantities can give the correct ranking for that pair.

The :download:`shared projection test <../matrix-multiplication/networks/bridge/grid/traffic/cycle-transfer.csv>`
applies the original 32,768 fold to a new schedule. Fresh DRAM totals
were 632.46 GiB for register joins, 299.10 GiB for shared projection
and 334.61 GiB for fused depth eight. The new grid reads 89.57 GiB
more than the tree and writes 125.08 GiB less. The fitted 1.51274 ps
per DRAM byte gives 485.82 ms for the grid and 543.50 ms for the tree,
conditional on those measurements. Predicted savings were 10.61%
against 8.76% observed. The separate fit using only arithmetic and
logical references predicts 17.66% saved before profiling.

In the :download:`cache tiling test <../matrix-multiplication/networks/bridge/grid/traffic/tiled-transfer.csv>`,
logical FP32 references fell 1.73% between grids, DRAM traffic fell
37.41% and L2 traffic fell 4.19%. The same held-order model using
DRAM predicted 302.88 ms for the new grid, 15.07% low. Including
L2 gave 367.38 ms, 3.02% high. With both counters the fitted saving
against fused Strassen was 30.41%, compared with 32.69% observed on
the two original inputs. Both predictions use measured traffic at
the held-out order. The 72 main rounds are separate from this study.
Run ``--run tiled --output fresh``
to collect the paired times. The separate counter run uses
``--run tiled-traffic --events fresh/tiled-events.json --output profile``
on the same card with CUPTI access.

On M5, the :download:`counter probe <../matrix-multiplication/networks/bridge/grid/m5/traffic/m5.json>`
found only GPU timestamps through Metal. The byte field reported by
IOKit failed the transfer check. No CUDA byte price is applied to M5.

Run the following checks offline. Fresh A6000 measurements use
``--run traffic --output counters`` with CUPTI 12.9, access to hardware
counters and g++ with C++17 support. The separate M5 probe accepts
``--run m5-probe --output probe`` on macOS.

.. code-block:: sh

   python3 -B -S bridge/grid/traffic/calibrate.py
   python3 -B -S bridge/grid/traffic/test_fit.py
   python3 -B -S bridge/grid/traffic/check_cycle.py
   python3 -B -S bridge/grid/traffic/tiled_check.py
   python3 -B -S bridge/test_package.py
   python3 -B -S bridge/grid/m5/traffic/probe.py

Reducing time at fixed order
----------------------------

The :download:`rescheduled D2 <../matrix-multiplication/networks/locality/summary.csv>`
uses the same 3,990 products. CUDA thread blocks share input reads,
two streams execute the batches and a third applies the output maps
in order. D2 saved 15.21% against its original implementation at
5,120 and 14.60% at 10,240. Its extra arrays occupied 2.92 and
11.69 GiB respectively. At 10,240 it saved 9.94% against original
HS2 and 0.05% against HS2 with the same explicit FP32 kernel
(eight wins each). At 5,120 original HS2 was faster.

The :download:`block-sparse layout tests <../matrix-multiplication/networks/sparse/compact/summary.csv>`
kept the same 16-group cycle. At order 32,768, a one-level circuit
reordered 2,048-wide blocks while forming the signed operands and
recovered outputs in their original order. This saved 10.61% against
the original control and 4.74% against a direct method using the same
six batches and library configuration with layout changes timed.
Direct won with the layout changes supplied for free and on the
smaller 1,024-wide blocks against the original control.

.. _cuda-replay:

A new CUDA input
----------------

A separate replay uses seed 20261227 and the original plan and kernel
hashes. D2 lost every round at 10,240. At both larger orders D2 won
all six rounds against both controls on both clocks. The results
for this seed remain separate from the original sweep.

.. list-table:: RTX A6000 replay, GPU times and D2 savings
   :header-rows: 1

   * - Order
     - D2 ms
     - HS2 ms
     - cuBLAS ms
     - vs HS2
     - vs cuBLAS
   * - :download:`10,240 <../matrix-multiplication/networks/cuda-replay/n10240-20261227.json>`
     - 93.63
     - 87.43
     - 89.27
     - −7.02%
     - −4.39%
   * - :download:`20,480 <../matrix-multiplication/networks/cuda-replay/n20480-20261227.json>`
     - 564.71
     - 626.75
     - 735.56
     - 9.81%
     - 23.29%
   * - :download:`40,960 <../matrix-multiplication/networks/cuda-replay/n40960-20261227.json>`
     - 4,009.48
     - 4,974.01
     - 6,158.72
     - 19.32%
     - 34.88%

At 40,960 the wall savings were 19.31% and 34.88%, respectively.
D2's relative Frobenius error was :math:`4.92\times10^{-5}` on that
input.

From ``matrix-multiplication/``, regenerate the schedules and verify
both sets of records without running CUDA.

.. code-block:: bash

   python3 -B check_cuda_trials.py
   python3 -B check_cuda_scaling.py
   python3 -B networks/check_cuda_replay.py
   python3 -B -S networks/cuda_crossover.py --check

For fresh runs see the :download:`reproduction guide <../REPRODUCING.md>`
and the :download:`CUDA protocol <../matrix-multiplication/cuda-trials.md>`.

Earlier controls
----------------

At 8,192, :doc:`reference/metal` compares a different six-coordinate
construction with two different Strassen stopping depths. At 10,240,
:doc:`reference/batches` includes direct MPS and seven other methods
with a larger memory pool. Those timings describe earlier schedules.
Use the three-way M5 test for a direct comparison between D2 and MPS.
