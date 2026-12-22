t-two
=====

When do arithmetic savings over Strassen survive on a GPU?
----------------------------------------------------------

`Repository <https://github.com/sashakolpakov/t-two>`__ ·
`Research archive <https://github.com/sashakolpakov/t-two/blob/main/RESEARCH.md>`__ ·
:doc:`contributing`

A matrix product can use fewer multiplications and take longer. The sums
around those multiplications have to fit somewhere. This guide follows the
calculation from a tensor identity to a complete Metal command on an Apple M5.

.. list-table::
   :header-rows: 1

   * - Start with a question
     - Follow the evidence
   * - Why can we share products?
     - :doc:`primer`
   * - Where does 24.17% come from?
     - :doc:`reference/cycle`
   * - Why did an early GPU win reverse?
     - :doc:`reference/metal`
   * - Which sums fit below two GiB?
     - :doc:`reference/storage`
   * - Can I verify the results without a GPU?
     - :doc:`verification`

The arithmetic theorem and the fastest measured schedule use **different
tensor decompositions**. The theorem covers every integer order from 8192.
The confirmation experiment covers one order, 10240, on one device.

Read the :download:`short paper <../manuscript/labels.pdf>` or download the
:download:`full technical reference <../manuscript/balanced-products.pdf>`.
The numbered chapters below preserve the reference’s section numbers,
proofs, tables and circuit listings.

.. toctree::
   :caption: Getting started
   :maxdepth: 1

   primer
   verification
   experiments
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
