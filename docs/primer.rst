A first product on a grid
=========================

Consider the upper left block of a two-by-two product. It needs
:math:`A_{00}B_{00}+A_{01}B_{10}`. Multiplying the two sums instead
gives two unwanted terms, :math:`A_{00}B_{10}` and :math:`A_{01}B_{00}`.
The question is whether we can remove them without multiplying them
separately.

A four-point filter
-------------------

Take two input pairs :math:`(a,b)` and :math:`(c,d)`. Make four copies of
the calculation with the following weights and operands.

.. list-table::
   :header-rows: 1

   * - Point
     - Weight
     - Left
     - Right
   * - 0
     - +1
     - 0
     - :math:`-c-d`
   * - 1
     - −1
     - :math:`a-b`
     - 0
   * - 2
     - +1
     - :math:`a`
     - :math:`c`
   * - 3
     - −1
     - :math:`b`
     - :math:`-d`

The weighted sum of the products is :math:`ac+bd`. The weighted sum of
either input column is zero. The weights also sum to zero. Consequently
a term disappears if only one input varies along this coordinate or
if neither does. We still used two nonzero products. The benefit comes
when many block contributions share several coordinates.

From a filter to the tensor
---------------------------

Introduce a matrix :math:`Z` of test values. The coefficient of
:math:`Z_{ij}` in the following expression is exactly the desired output
entry.

.. math::

   \sum_{i,h,j} A_{ih} B_{hj} Z_{ij}.

The **tensor** records those coefficients. A decomposition expresses
the sum as products of three linear forms. In a program we apply the
first two forms to the inputs, multiply the results and run the third
map backwards to collect the output. This is why the transpose of a
linear circuit appears in the operation counts.

A **torsor** is a set with a group action for which exactly one group
element takes any chosen point to any other. On a circle of ten positions
we can talk about moving three places without naming a first position.
After choosing zero, that move is addition modulo ten. All three slots
must agree on the numbering.

Two ways to use the structure
-----------------------------

**Cancel mixed terms.** Give each of the three indices two digits.
The six coordinates each play the role of the filter above. In each of
eight rows a slot ignores two coordinates. Of the 512 ways to pick one
row per slot, 16 survive the filter. Eight give the products we want.
The other eight cancel in pairs. See :doc:`reference/cycle` for the
actual assignment and :doc:`reference/omissions` for what is minimal.

**Group products for reuse.** Start instead with a decomposition of
the order-20 product into 3990 products. Translate an entire batch,
keeping its pattern of shared operands. Twenty blocks per side at order
10240 give a block side of 512. One FP32 block then occupies exactly
one MiB. See :doc:`reference/batches` for the 29 batches and
:doc:`reference/storage` for the memory layout.

A test with zeros
-----------------

Suppose only the main diagonal and adjacent diagonals of the left
block matrix can be nonzero, and only the upper triangle of the right
one. Each allowed block is dense. Three block rows give 14 paths
:math:`(i,h,j)` along which :math:`A_{ih}B_{hj}` can be nonzero.
Eight form a complete two-by-two multiplication. Replacing that part
by Strassen's seven products leaves 13 products.

To find out whether this helps in practice, compare with a batch of
the 14 allowed paths on the same device. Both methods already skip
the zeros. The :ref:`M5 and CUDA measurements <block-results>` show
how the value of saving one product changes with block width.

At :ref:`ten blocks per side <hexagon-masks>`, the same masks give
154 possible paths and 144 packed products. Compare with dense
two-strip Strassen to measure the entire saving. Compare with the
154 paths to measure what the extra substitutions contribute once
both programs skip the zeros.

Reading the bounds
------------------

A real scalar addition, subtraction, multiplication or nonunit scaling
costs one. A sign change or copy costs zero. A fused multiply-add counts
as two. A linear operation on a block of side :math:`m` costs :math:`m^2`.
These units give a reproducible comparison even when the hardware changes.

The competing trees may pad, split into rectangular boxes and stop
independently. :doc:`reference/envelope` specifies their allowed charges.
The finite check covers orders 8192 through 32764. Above that interval,
an order-four formula needs 48 children where two binary levels need 49.
:doc:`reference/propagation` shows how the proof absorbs the extra
additions and rounding. The original six-coordinate plan certified
24.17% against standard Strassen trees. The
:ref:`weighted grid with a choice of top split <weighted-guarantee>`
raises that guarantee to 24.73% with the same order threshold.
A timing claim needs a separate experiment.
