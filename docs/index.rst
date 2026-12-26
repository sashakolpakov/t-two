t-two
=====

A Tensor–Torsor Approach to Matrix Multiplication
----------------------------------------------------------

`Repository <https://github.com/sashakolpakov/t-two>`__ ·
`Research archive <https://github.com/sashakolpakov/t-two/blob/main/RESEARCH.md>`__ ·
:doc:`contributing`

How much does the selected grid save?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :ref:`weighted grid <weighted-guarantee>` uses at least **24.73%
fewer scalar operations** than the specified Strassen trees at every
dense integer order from 8,192. The bound includes all three linear maps
and the optional top split. Timing depends on the order and on how both
circuits reuse intermediate results.

**Fresh inputs.** With :ref:`three fresh inputs per order <fresh-grid>`,
the same grids saved **60.88%, 57.27% and 32.88%** against
fused Strassen at 16,384, 20,480 and 32,768 respectively. They took
5.12×, 4.30× and 7.19× the direct time on those
inputs. Each control has 12 paired rounds per order. The two dense
controls use cuBLAS and the cycle uses direct block paths.

The original comparisons in the paper used different inputs.

* **Dense, orders 16,384 and 20,480.** With :ref:`the first projection
  on chip and grouped prefixes <dense-prefix>` the selected grid saved
  **60.64% and 57.32% of GPU time** on the RTX A6000 against fused
  eleven-level Strassen. The operation savings were 29.33% and 28.36%.
  These pairs used the Strassen depth that minimizes arithmetic and
  included no direct cuBLAS run. The :ref:`original sweep <carrier-sweep>`
  used an earlier grid implementation. At 10,240 it took 50.84% longer
  than the fused ten-level tree.
* **Block sparse, order 32,768.** Against fused depth-eight Strassen
  the grid used **25.97% fewer operations** and saved **32.69% of GPU
  time** on a 16-group cycle. Direct paths took 50.99 ms against the
  grid's 357.95 ms in a separate pair. Compare :ref:`all three controls
  <tiled-cycle>` and the :ref:`traffic measurements <traffic-calibration>`.

The original dense prefix and sparse tiling results each use four paired rounds
on each of two inputs. The first input also served for tuning. Savings
are medians of the eight within-round percentages for each control.

:download:`Read the paper <../manuscript/harmonic.pdf>` ·
:download:`Browse all orders offline <../matrix-multiplication/networks/orders/all-orders.html>` ·
:ref:`Verify the tables or run new pairs <single-file>`

How do the earlier experiments compare?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The starting point is `Hexagon 2612.05811v3 <https://hexagonmath.org/2612.05811v3>`__.
The six-coordinate construction guarantees **24.17% fewer operations**
against the specified Strassen trees for every integer order from 8,192.
The original dense timings use the cyclic LITA schedule D2. At 10,240
on the Apple M5 it saved **10.83%** over two-strip Strassen with
1,993.25 MiB of shared buffers. At 40,960 on an RTX A6000 it saved
**19.47%** over two-strip Strassen and **35.05%** over direct cuBLAS,
using a 31.14 GiB pool. The :ref:`carrier audit <selected-grids>` identifies
the construction timed in each experiment.

In the :ref:`fixed CUDA schedules <cuda-operation-counts>` the operation
saving grows from 25.12% to 25.44% across four orders. At 10,240 the
extra map time outweighs the product saving. D2 wins at 20,480 and
every larger tested order. The :ref:`standalone package <single-file>`
checks the counts offline and runs new trials locally or over SSH.

The :ref:`second two-method M5 session <m5-two>` used the same inputs,
kernels and method order. D2 won 23 of 24 rounds again, saving **9.79%**
of GPU time. On CUDA at 20,480 the
:ref:`fused change of means <cuda-two>` saved **6.62%** over two-strip
Strassen in 16 wins. It cut D2's relative error by about one third.

The :doc:`companion paper <networks>` asks which blocks a
tensor tells us to multiply. The :ref:`ten-block tests <hexagon-masks>`
measure the resulting circuits against the original two-strip Strassen
implementation at the same orders.

At 10,240 with a tridiagonal left factor and upper triangular right
factor, the recovered circuit saved **76.11% on M5 and 76.06% on
A6000** against two-strip Strassen. Both algorithms returned the
complete output. Much of the saving comes from skipping zeros.
Replacing 154 admissible products with 144 saved **2.30% on M5 and
2.86% on A6000** against a batch that already skips the zeros.
At 20,480 the A6000 saved 4.04% against this same path control.

.. list-table::
   :header-rows: 1

   * - Start with a question
     - Follow the evidence
   * - Which sparse controls did the grid beat?
     - :ref:`tiled-cycle`
   * - Does the two-method M5 comparison repeat?
     - :ref:`m5-two`
   * - What happens with the same two-method protocol on CUDA?
     - :ref:`cuda-two`
   * - What changes at the original dense test sizes?
     - :ref:`hexagon-masks`
   * - How does 24.17% improve to 24.73%?
     - :ref:`weighted-guarantee`
   * - What changes when the reference also skips the zeros?
     - :ref:`hexagon-arithmetic`
   * - Why can we share products?
     - :doc:`primer`
   * - Which block sizes and graphs can we recover?
     - :doc:`networks`
   * - What do thirteen products save over fourteen?
     - :ref:`block-results`
   * - What does the equilateral triangle change?
     - :ref:`triangle-test`
   * - What if both inputs are tridiagonal?
     - :ref:`band-test`
   * - Do the dense order-three formulas beat one Strassen level?
     - :ref:`dense-pairs`
   * - How much did D2 save over direct MPS?
     - :ref:`m5-replay`
   * - When does the cyclic schedule beat cuBLAS?
     - :doc:`experiments`
   * - How much does a smaller error cost?
     - :ref:`mean-change`
   * - Where does 24.17% come from?
     - :doc:`reference/cycle`
   * - Why did an early GPU win reverse?
     - :doc:`reference/metal`
   * - Which sums fit below two GiB?
     - :doc:`reference/storage`
   * - Can I verify the results without a GPU?
     - :doc:`verification`

Download the papers
-------------------

* :download:`From continuous potentials to matrix multiplication (87 pages) <../manuscript/harmonic.pdf>`
  develops the graph recovery method and compares the resulting circuits
  with library calls and other block algorithms.
* :download:`A Tensor–Torsor Approach to Matrix Multiplication <../manuscript/labels.pdf>`
  connects the arithmetic bound to the Apple M5 and CUDA experiments.
* The :download:`technical reference <../manuscript/balanced-products.pdf>`
  gives the detailed proofs, tables and circuit listings. The numbered
  chapters below follow its section numbering.

.. toctree::
   :caption: Getting started
   :maxdepth: 1

   primer
   networks
   experiments
   verification
   implementation

.. toctree::
   :caption: Arithmetic and proofs
   :maxdepth: 1

   reference/operations
   reference/translations
   reference/orbit
   reference/envelope
   reference/replacement
   reference/propagation
   reference/cycle
   reference/prices

.. toctree::
   :caption: From tensors to kernels
   :maxdepth: 1

   reference/metal
   reference/pairs
   reference/omissions
   reference/registers
   reference/lift
   reference/batches
   reference/basis
   reference/digits
   reference/storage

.. toctree::
   :caption: Interpretation and sources
   :maxdepth: 1

   reference/comparisons
   reference/conclusions
   reference/circuit
   reference/literature
   contributing
