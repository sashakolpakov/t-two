From continuous potentials to matrix multiplication
===================================================

:download:`Read the 87-page companion paper <../manuscript/harmonic.pdf>`
· :download:`Inspect the original 26 two-method comparisons offline <../matrix-multiplication/networks/paired-products.html>`
· :ref:`Compare the 72 paired rounds <fresh-grid>`
· :ref:`Reproduce the GPU comparisons <single-file>`
· :download:`Explore the weights <../matrix-multiplication/networks/explore.html>`

The companion follows one product from a voltage experiment to a tensor,
then back to a list of measurements and products. The :ref:`Section 18
comparisons <latest-hs2>` measure the effect of the block pattern.
Sections 20.20–20.21 compare selected weighted grids with fused
Strassen and direct multiplication on the same input arrays.

.. contents:: In this guide
   :local:
   :depth: 1

Which size does the tensor determine?
-------------------------------------

Suppose a tridiagonal block matrix multiplies an upper triangular one.
With three outer indices and dense two-by-two blocks the three active
spaces have dimensions 28, 24 and 32. Moving a linear operator between
two slots and requiring all coefficients to agree gives a linear
system. Its solutions form an algebra. The three such algebras recover
three vertex classes of weight two in each layer of the index graph.
The recovered pattern has fourteen outer paths. Eight lie in one dense
two-by-two multiplication, so one Strassen substitution gives thirteen
block products.

The paper also solves a continuous model that chooses its own sampling
points. Centering, identity covariance and a distance potential force
a regular simplex. At order three the tetrahedron gives 25 products.
With a candidate list informed by a published decomposition, a separate
linear program recovers 23 signed products. The unrestricted shortest
order-three formula remains undetermined here. See
:ref:`dense-pairs` for separate comparisons against one dense Strassen
level on each device.

How many substitutions fit?
----------------------------

Consider :math:`N` allowed triples :math:`(i,h,j)`. A complete
:math:`2\times2\times2` set of triples is a cube. If :math:`m`
chosen cubes have no paths in common, replacing their eight products
with seven leaves :math:`N-m` products. They may still share input
entries and output destinations.

For a block-tridiagonal left factor of outer order :math:`q\ge3`, two inner indices can have
two common rows only when they are consecutive. Suppose the sets
:math:`J_h` of allowed columns in rows of the right factor satisfy
:math:`J_1\supseteq J_2\supseteq\cdots`. The maximum number of
substitutions is then

.. math::

   M=\sum_{v\text{ even}}\left\lfloor |J_v|/2\right\rfloor.

Each adjacent pair has one even endpoint :math:`v`. Each cube
at that endpoint consumes two distinct diagonal paths
:math:`(v,v,j)`. Pairing indices :math:`(1,2),(3,4),\ldots` and
pairing columns inside each even row attains that bound. A dense
or upper triangular right factor satisfies the nesting condition.
This is optimal among independent cube substitutions. The
:download:`operation counts <../matrix-multiplication/networks/mask-tradeoffs.csv>`
also list additions and the coefficient costs for these circuits.

.. _weighted-guarantee:

A stronger arithmetic guarantee
--------------------------------

The :doc:`original six-coordinate circuit <reference/cycle>` and its
rank-48 extension save 24.17% against standard Strassen trees from
order 8,192. A weighted circuit with the option of one binary split
at the top raises the guaranteed saving to **24.73%**. We count real
operations, including nonunit scalings and the maps on both inputs
and the output.

Use a core of side :math:`2t^2b` with :math:`20\le t\le48` and
classical leaf side :math:`4\le b\le16`. The weight parameter is
five for even :math:`t` and four for odd :math:`t`. For each integer
order from 8,192 to 32,764, price four core sizes below the order and
four at or above it. Pad to a larger core or add three rectangular
boxes to a smaller one. If the rounded-up half order has
already been priced, also consider seven children of that order
plus the standard eighteen half-size block additions. The binary
split is chosen at 12,564 of the 24,573 orders. A second cost check
absorbs rounding for the rank-48 extension to every larger order.

.. list-table:: Same weighted plans under three reference prices
   :header-rows: 1

   * - Reference charge per split
     - Largest finite ratio at order
     - Uniform saving
   * - Standard, 18 additions
     - 11,916
     - 24.73%
   * - Winograd, 15 additions
     - 8,239
     - 21.09%
   * - Discounted, 12 additions
     - 11,916
     - 16.93%

The :download:`certificate <../matrix-multiplication/networks/weighted-bound.json>`
records exact rational ratios, the maximizing plans and a digest
of all selected plans. See :doc:`verification` to recompute it with
the Python standard library.

.. _hexagon-arithmetic:

Composing two arithmetic savings
---------------------------------

The :ref:`ten-block experiments <hexagon-masks>` use library leaves.
A separate arithmetic calculation puts a six-coordinate circuit
inside each packed block. Write :math:`k` for the block side,
:math:`N` for the path count and :math:`D` for the number of nonempty
outputs. The path control evaluates a standard Strassen tree for each
path, then makes :math:`N-D` block additions. Let :math:`H(k)` bound
the reference tree cost from below. For :math:`m` disjoint substitutions
and an inner circuit of cost :math:`U(k)` the comparison is

.. math::

   \begin{aligned}
   C_{\rm ref} &\ge N H(k)+(N-D)k^2,\\
   C_{\rm packed} &\le (N-m)U(k)+(N-D+14m)k^2 .
   \end{aligned}

A substitution uses eighteen block additions in place of four.
At :math:`k=1{,}024` the weighted inner circuit gives arithmetic
savings of at least 19.82%, 17.72% and 17.51% for a dense, upper or
tridiagonal right factor. At :math:`k=2{,}048` the corresponding bounds
are 30.16%, 28.32% and 28.13%. Applying the uniform 24.73% bound
to every tile from side 8,192 gives at least 31.42%, 29.59% and
29.41%, respectively, for the three ten-block products. The
:download:`arithmetic table <../matrix-multiplication/networks/hexagon-bounds.csv>`
rounds savings down to whole basis points. These percentages concern
operations. The reference uses an independent tree per path.
An implementation that shares forms across paths can fall outside
this comparison. The measured mask timings use whole-block GEMMs in the
selected cubes. Testing the combined bound requires the weighted inner grids.

At dense order 10,240 the :ref:`selected grid <selected-grids>`
reproduced the finite selector's bill of 505,508,808,975 operations
and saved 24.79% of GPU time against the original ten-level signed
implementation on the A6000. In the :ref:`subsequent sweep <carrier-sweep>`
the grid streamed its work by the first digit. At this order it saved
21.69% against the original signed implementation and lost all eight
rounds against the fused signed implementation. Both signed programs
use the same arithmetic tree.

For an unmasked order of 40,960 one can apply the
:doc:`rank-48 outer step <reference/circuit>` to 48 weighted products
of side 10,240. The count includes 410 additions of blocks of that
side. The resulting arithmetic saving is at least **29.73%** against
the standard Strassen trees. This order-specific estimate and the
:ref:`CUDA replay <cuda-replay>` use different algorithms.

When the sparse control also shares work
----------------------------------------

For any support of full square blocks of power-of-two side at least
2,048, a weighted grid saves **at least 23.24% of arithmetic** against
every common depth of the standard seven-product formula when both
programs share the input and output maps. Theorem 26 in Section 20.10
uses the ratio of distinct participating blocks (including outputs)
to supported paths to choose one of two grids. The size condition
applies to individual blocks.

The :download:`arithmetic table <../matrix-multiplication/networks/sparse/weighted-cycle.csv>`
compares the weighted grid with several controls. On the 16-group
cycle at width 2,048, the saving is 69.99% against direct paths and
25.97% against the best shared signed depth. Repeating those same
weighted maps on every path would cost 378,635,645,952 operations.
Sharing reduces the count to 329,936,104,704, a 12.86% saving.
Storing all three FP32 arrays at once would take 213.42 GiB.
The :download:`offline report <../matrix-multiplication/networks/orders/all-orders.html>`
lets you change the arithmetic comparison. On the :ref:`three fresh cycle
inputs <fresh-grid>` the grid saved 32.88% of GPU time against fused
depth-eight Strassen. Direct paths ran 7.19 times as fast as the grid
in their own pairs. The :ref:`original streaming plan <selected-grids>`
used 28.71 GiB of workspace. The :ref:`tiled version <tiled-cycle>`
retains two more tables, bringing the total to 29.51 GiB before arrays,
validation and library storage. Above width 2,048 the uncut-grid table
can use a different selection from the signed prefix in Theorem 26.

A longer degree-two cycle scales every arithmetic bill by the same
factor when its block width stays fixed. With both programs fused at
width 2,048 the :download:`data reference count <../matrix-multiplication/networks/bridge/grid/access.csv>`
is 648.02 GiB for the weighted grid and 325.64 GiB for the signed tree.
These totals count FP32 array reads and writes in the source. Hardware
traffic depends on the compiler and memory hierarchy.
In the :ref:`counter study <traffic-calibration>`, the fused programs
moved 632.67 and 334.62 GiB through DRAM. The break-even price moves
from 0.334 operations per logical byte to 0.362 per measured DRAM byte.
This threshold is specific to the pair. The fitted coefficient uses
many schedules and tests transfer across orders. Logical bytes give
a finite fitted price of 0.388 operations per byte. With measured
DRAM traffic the arithmetic coefficient reaches zero, leaving no
finite ratio of the two fitted coefficients.

With :ref:`the first projection on chip <carrier-sweep>`, the grid
omits 264.61 GiB of intermediate stores and reads. Passing along the
addresses of signed copies removes another 21.79 GiB. The logical
total falls to 361.62 GiB and the break-even price rises to 2.997
operations per logical byte. Cache tiling reduces the volume further
to 355.35 GiB and moves this threshold to 3.630. The arithmetic count
remains unchanged. In the earlier two-input counter study, the DRAM
comparison favored the grid at every nonnegative price, with 186.47
GiB against 334.62 GiB for the tree.

At dense orders 16,384 and 20,480, keeping each product on chip through
its first projection removes 36.92% of logical FP32 traffic. This is
a count of array references. The :ref:`dense stage measurements
<dense-prefix>` combine fusion, vector loads and a change in how CUDA
threads divide the work. Reordering the same fused kernel's prefixes
then isolates the effect of grouping nearby inputs. In the :ref:`full
three-input comparisons <fresh-grid>` the grouped grid saved 60.88%
and 57.27% of GPU time against fused depth-eleven Strassen. Direct
cuBLAS was 5.12 and 4.30 times as fast as the grid, respectively.

.. _block-results:

Do the thirteen products save time?
-----------------------------------

For the tridiagonal times upper triangular example, use dense blocks
of side 1,024. The resulting matrices have order 3,072. On one RTX
A6000 the thirteen-product circuit took **1.893 milliseconds**.
Its closest competitor used all fourteen admissible paths, with the
same packing and batching kernels. That took **1.945 milliseconds**.
The paired GPU saving was **3.41%**, and the circuit finished first
in all 16 rounds. Direct cuBLAS took 2.421 ms, giving a larger saving
of 22.61%. The path comparison isolates the extra value of replacing
eight products with seven after exploiting sparsity.

On an Apple M5 the same circuit took **14.256 ms** against **14.846 ms**
for the path batch, saving **2.61%** in paired GPU time. It finished
first in 12 of 16 rounds. At tile width 512 the saving on the M5 was
6.57%, while on the A6000 the circuit took 4.95% longer than the
path batch. The number of products fell in both cases. Time spent
forming signed sums and assembling the output can absorb the saving.

For the two dense order-three formulas, direct MPS and cuBLAS had
lower paired GPU times at every tested width on their respective
devices. Those formulas have no zero blocks to skip.

Does the saving recur on fresh inputs?
--------------------------------------

After choosing width 1,024 from the sweep, we repeated the thirteen
products with three new pairs and eight rounds per pair. Against the
fourteen-path control, each seed gave a positive median GPU saving
on both devices.

.. list-table:: Order 3,072, seeds 29601, 29602 and 29603
   :header-rows: 1

   * - Device
     - GPU saved
     - GPU wins
     - Wall saved
     - Wall wins
   * - :download:`M5 <../matrix-multiplication/networks/thirteen-m5.json>`
     - 1.99%
     - 17/24
     - 2.58%
     - 15/24
   * - :download:`A6000 <../matrix-multiplication/networks/thirteen-a6000.json>`
     - 3.46%
     - 22/24
     - 3.42%
     - 22/24

The M5 illustrates why we keep the pairing. Separate medians of
14.431 ms for the circuit and 14.395 ms for the paths suggest a small
loss. Comparing the two methods round by round gives a median
**0.277 ms saving**. On the wall clock one of the three input pairs
gave a slight loss of 0.16%. The largest relative errors on both
devices were :math:`9.47\cdot10^{-7}` for the circuit and
:math:`5.74\cdot10^{-7}` for the paths.

.. _triangle-test:

Do the coefficients matter at fixed product count?
---------------------------------------------------

Let :math:`U_p,V_p` be the two input coefficient arrays at product
:math:`p`, and :math:`W_p` the coefficients that send the product
to its output destinations. Independent relative product noise
motivates the score

.. math::

   \Phi=\sum_p \lVert U_p\rVert_F^2
                \lVert V_p\rVert_F^2 \lVert W_p\rVert_F^2.

A path contributes one. With the signed Strassen rule each substituted
cube contributes 32 in place of eight, giving :math:`N+24m`.
Using the equilateral triangle for the same seven products gives the
minimum :math:`N+128m/9` within this family
of independent substitutions. At :math:`N=14,m=1`, the score falls
from 38 to :math:`254/9` while the product count stays at thirteen.

The :download:`M5 <../matrix-multiplication/networks/triangle-m5.json>`
and :download:`A6000 <../matrix-multiplication/networks/triangle-a6000.json>`
tests reused the two input pairs from the width sweep at order 3,072.
With the triangle the observed relative error was **13.57–13.65% lower**
than with signed coefficients on both devices. Loading and applying
the coefficients increased paired GPU time by **4.22% on the M5**
and **4.80% on the A6000**. The fourteen paths still gave smaller
errors. Comparing the two thirteen-product formulas tests coefficient
choice separately from the number of multiplications.

Compare the original sweep on both devices
-------------------------------------------

Choose GPU or wall time and expand any circuit. Each row uses two seeds
and eight rounds per seed. Multiply tile width by outer order for the
full matrix order. The two devices used the same seeds. The
:download:`stream comparison <../matrix-multiplication/networks/block-streams.json>`
found 35 and 53 values differing by one FP32 step per 33,554,432 samples
respectively. We pair calls on the same device and input.

* **ms** is the circuit's median time, including packing and output
  recovery. **Wins** counts rounds in which it beat all three controls.
* The percentages give median paired time saved against the masked
  path batch, one dense Strassen level and direct MPS or cuBLAS.
  Positive means faster. For the two dense formulas, the fourth method
  is the other formula and the path column is empty.
* **Error** is the larger relative Frobenius error against the full
  FP64 product across the two inputs. The limit was :math:`3\cdot10^{-5}`.

.. block-results::

:download:`All methods and both clocks (CSV) <../matrix-multiplication/networks/block-comparison.csv>`
· :download:`Metal, small tiles <../matrix-multiplication/networks/structured-m5.json>`
· :download:`Metal, large tiles <../matrix-multiplication/networks/structured-m5-large.json>`
· :download:`CUDA <../matrix-multiplication/networks/structured-a6000.json>`

The :doc:`dense D2 trials <experiments>` use a different tensor and
large square matrices. Their Strassen control splits the product into
two strips and uses three outer levels.

.. _band-test:

When both factors are tridiagonal
-----------------------------------

In a product of two block-tridiagonal matrices, each inner index
contributes the product of its two degrees. At outer order :math:`q`
the two ends give four paths each and the other indices give nine
each, so there are :math:`9q-10` paths. Pairing adjacent indices
gives :math:`\lfloor q/2\rfloor` disjoint dense cubes. Replacing
each cube's eight products with seven leaves 24 of 26 at order
four and 41 of 44 at order six.

Each row below uses two input pairs with blocks of side 1,024.
The first two percentages compare the packed circuit with the
path batch. The last compares it with an unmasked library call.

.. list-table:: Paired savings with tridiagonal blocks on both sides
   :header-rows: 1

   * - Device
     - Matrix order
     - GPU vs paths
     - Wall vs paths
     - GPU vs library
   * - M5
     - 4,096
     - 3.49%
     - −0.48%
     - 54.42%
   * - A6000
     - 4,096
     - 0.60%
     - 0.66%
     - 38.90%
   * - M5
     - 6,144
     - 2.91%
     - 3.48%
     - 77.52%
   * - A6000
     - 6,144
     - 0.84%
     - 0.52%
     - 66.94%

At 4,096 on the M5 the circuit won 12 of 16 GPU comparisons against
paths, but only 7 of 16 on the wall clock. At 6,144 it won 15 of 16
on both clocks. Most of the saving against the direct library comes
from using the masks. See the :download:`Metal records <../matrix-multiplication/networks/band-m5.json>`
and :download:`CUDA records <../matrix-multiplication/networks/band-a6000.json>`.

Why two extra points?
---------------------

Hold three leaves of a unit star at potentials :math:`x_1,x_2,x_3`.
The central voltage is their mean. Consequently the four potentials
satisfy :math:`-3x_0+x_1+x_2+x_3=0`. If we measure two voltages only
through their weighted pairing, adding a constant to either one changes
nothing. Of the four dimensions, harmonicity uses one and the arbitrary
voltage origin uses another. Two dimensions remain for digit values.

The same argument works for any nonzero weights of total mass zero.
For :math:`t` digit values use :math:`t+2` points. A centered pair
of maps covering all dimensions is necessarily a pair of dual bases
on the quotient. To kill an entire additional mixed pairing at a single
label while retaining both original contractions requires at least
:math:`2t+2` points there. The cycle instead pairs mixed contractions
that agree under a permutation of their coordinates.

Two measures of error
---------------------

Give points 0, 1 and 2 weights :math:`(-m,-m,m)`. The remaining
:math:`t-1` points take signs summing to :math:`m`.
The real multiplication identity and the occupied grid stay fixed.

* If we perturb each expanded coefficient separately, the worst absolute
  path sum grows as :math:`t^5/m^3`. The largest allowed :math:`m=t-1`
  brings its order down to :math:`t^2`.
* If independent relative noise affects the products after the input
  sums, the root-mean-square amplification grows as
  :math:`t/m^2+m^2/t`. Only :math:`m` of order :math:`\sqrt t` keeps it
  bounded. The limiting optimum is about :math:`0.801\sqrt t`.

These results apply to this family of weights. Rounding of intermediate
sums, input means and correlations can change the measured ordering.
At order 4,096 with 32-wide leaves, on three centered Gaussian inputs
an RTX A6000 gave median relative error 0.00000584 for the square-root
choice and 0.00001137 for alternating signs. The square-root choice
lost on Gaussian inputs shifted by one. The explicit grid took about
121 ms while direct cuBLAS took 5.47 ms on the centered samples.

.. _mean-change:

How much does the change of means cost?
----------------------------------------

The existing order-20 schedule uses two groups of ten indices. The
harmonic extension of a ten-leaf star gives the group mean. Changing
the two means and applying a small triangular matrix to the paired
coordinates gives a cheap invertible map :math:`H`.
We form :math:`HAH^{-1}` and :math:`HBH^{-1}`, run the same product
and undo the transformation on the output. All three passes are timed.

At 20,480 on an RTX A6000, we timed just the fused change and
two-strip Strassen on two centered Gaussian pairs, seeds 20261222
and 20261223. The :download:`two-method result <../matrix-multiplication/networks/fused-pairs-a6000.json>`
is **588.05 ms against 631.47 ms**. The fused change saved 6.62%
and won 16 of 16 rounds on both clocks. The
:ref:`unmodified D2 comparison <cuda-two>` used the same input bytes.
Its maximum relative error was :math:`3.49\times10^{-5}`.
The fused program's largest relative
Frobenius error was :math:`2.33\times10^{-5}`, compared with
:math:`7.26\times10^{-6}` for Strassen.

The earlier five-method study asks a different question. Suppose the
largest acceptable relative Frobenius error is :math:`3\cdot10^{-5}`.
We chose this limit **after** collecting the five-method data. The five tested
methods used three centered Gaussian pairs and five rounds per pair.

.. list-table:: Order 20,480, separate centered-input study
   :header-rows: 1

   * - Method
     - Median GPU ms
     - Median relative error
     - Pairs passing
   * - Unmodified D2
     - 570.82
     - 3.484 × 10⁻⁵
     - 0/3
   * - Fused change
     - 590.76
     - 2.324 × 10⁻⁵
     - 3/3
   * - Two-pass change
     - 604.08
     - 2.324 × 10⁻⁵
     - 3/3
   * - Two-strip Strassen
     - 632.97
     - 7.255 × 10⁻⁶
     - 3/3
   * - Direct cuBLAS
     - 749.72
     - 1.810 × 10⁻⁶
     - 3/3

The **fused change** was the fastest eligible method in all 15 rounds
on both clocks. It added 3.66% to D2's GPU time, cut its relative error
by about one third, and saved 6.69% against Strassen and 21.09% against
direct cuBLAS. The two extra FP32 inputs occupy :math:`8n^2` bytes.
For a looser tolerance, unmodified D2 saved 9.94% against Strassen.
Both controls had smaller errors than either version of the change.
:download:`Vary the error budget offline <../matrix-multiplication/networks/cuda-accuracy.html>`
to see which methods pass on every input at a given order.

When both input means shift by one, the accuracy benefit can reverse.
On an order-10,240 shifted pair the relative error rose from
:math:`3.37\cdot10^{-5}` to :math:`3.87\cdot10^{-5}` with the change.
The separate signed and scaled controls in the paper test how much of
the improvement on stress inputs comes from those extra steps.

Reproduce the results
---------------------

Run the following checks from the repository root with NumPy installed.
These commands check the exact counts, the original sweep, the
follow-up runs and the 38 CUDA records for the grid and accuracy
experiments. The two scripts ending in ``_cuda.py`` audit both devices
when invoked without an output path.

.. code-block:: sh

   cd matrix-multiplication/networks
   python3 -B mask_tradeoffs.py | cmp - mask-tradeoffs.csv
   python3 -B check_blocks.py
   python3 -B confirm_thirteen.py
   python3 -B triangle_cuda.py
   python3 -B band_cuda.py
   python3 -B verify.py

See :doc:`verification` and the :download:`experiment guide <../matrix-multiplication/networks/README.md>`
for the CUDA replay and individual input seeds.
