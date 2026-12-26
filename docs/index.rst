t-two
=====

A Tensor–Torsor Approach to Matrix Multiplication
----------------------------------------------------------

`Repository <https://github.com/sashakolpakov/t-two>`__ ·
`Research archive <https://github.com/sashakolpakov/t-two/blob/main/RESEARCH.md>`__ ·
:doc:`contributing`

Which products ran faster?
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The selected weighted grids beat fused Strassen in **all 36 paired
rounds** on two RTX A6000s. **Direct multiplication won all 36 rounds**
against the grids. The GPU and wall clocks agreed on every winner.
The :ref:`72 rounds in Sections 20.20–20.21 <fresh-grid>` cover two dense
orders and one sparse cycle.

.. grid-summary::

The Strassen depth minimizes the scalar operation count. The grid
used 29.33%, 28.36% and 25.97% fewer operations than those trees,
respectively. Each direct comparison timed the grid again on the
same inputs. The dense control calls cuBLAS once. The sparse control
batches the products along admissible paths. The last column gives
the median of the paired ratios, so a value above 1× favors direct
multiplication.

The :ref:`weighted bound <weighted-guarantee>` guarantees at least
**24.73% fewer scalar operations** than the specified Strassen trees
at every dense integer order from 8,192. It includes all three linear
maps and the optional top split. The timings cover resident FP32
products with prepared schedules. The :ref:`dense diagnostics
<dense-prefix>` and :ref:`cycle measurements <tiled-cycle>` show how
reuse and memory traffic affect execution time.

:download:`Read the paper <../manuscript/harmonic.pdf>` ·
:download:`Browse all orders offline <../matrix-multiplication/networks/orders/all-orders.html>` ·
:ref:`Verify the tables or run new pairs <single-file>`

How much do the block patterns save?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In :ref:`Section 18 <latest-hs2>`, two-strip Strassen (HS2) evaluates
dense products even where blocks vanish. At order 10,240 with a
tridiagonal left factor and upper triangular right factor, the packed
circuit saved **76.37% of GPU time on M5 and 75.96% on A6000** against
HS2. At 20,480 on A6000 it saved **77.21%**.

Much of that gain comes from skipping zeros. In :ref:`separate tests
against admissible paths <hexagon-masks>`, replacing 154 block products
with 144 saved 2.30% on M5 and 2.86% on A6000 at order 10,240.
The saving was 4.04% on A6000 at 20,480.

On three dense input pairs the cyclic schedule D2 saved 8.62% against HS2
on the M5 at 10,240. On the A6000 it took 5.93% longer at 10,240 and
saved 9.94% at 20,480. The :ref:`CUDA stage timings <cuda-operation-counts>`
show how the input and output maps affect the crossover.

Earlier results
~~~~~~~~~~~~~~~~

`Hexagon 2612.05811v3 <https://hexagonmath.org/2612.05811v3>`__ gives
a 24.17% arithmetic guarantee for the six-coordinate construction.
In those original dense trials D2 saved 10.83% against HS2 at 10,240
on M5 with 1,993.25 MiB of shared buffers. At 40,960 on A6000 it saved
19.47% against HS2 and 35.05% against direct cuBLAS in a 31.14 GiB
pool. The :ref:`carrier audit <selected-grids>` identifies each timed
construction. A :ref:`separate change of means <cuda-two>` cut D2's
relative error by about one third at 20,480.

.. list-table::
   :header-rows: 1

   * - Start with a question
     - Follow the evidence
   * - How did the grid compare with both controls?
     - :ref:`fresh-grid`
   * - What did cache tiling change on the sparse cycle?
     - :ref:`tiled-cycle`
   * - Does the two-method M5 comparison repeat?
     - :ref:`m5-two`
   * - Which products beat two-strip Strassen?
     - :ref:`latest-hs2`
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
