Find a construction in the code
================================

All paths below start in the `matrix-multiplication directory <https://github.com/sashakolpakov/t-two/tree/main/matrix-multiplication>`_.
The repository contains several independent experiments. Use the checker
that belongs to a given set of records.

.. list-table::
   :header-rows: 1

   * - Question
     - Construction or data
     - Independent check
   * - How is the order-four circuit encoded?
     - :doc:`reference/circuit`
     - ``check_printed.py``
   * - Which core and border sizes win?
     - ``cycle-bound.json``
     - ``cycle_bound.py``
   * - What happens with seven to nine coordinates?
     - ``beyond_six.py``
     - ``check_beyond_six.py``
   * - How is the nine-coordinate GPU product sliced?
     - ``nine_metal.py``
     - ``check_nine_trials.py``
   * - Which larger batches fit together?
     - ``wide_metal.py``
     - ``check_wide_trials.py``
   * - What changes in the one-pass schedule?
     - ``direct_cyclic.py``
     - ``check_direct_graph.py``
   * - Which programs ran on fresh inputs?
     - ``confirmation_trials.py``
     - ``check_confirmation_trials.py``

Walk through one call
---------------------

#. ``confirmation_trials.specification`` asks the two-strip experiment
   for the two fixed methods and generates alternating orders. The
   returned plan describes named buffers, kernels and dispatches.
#. ``direct_cyclic.method`` starts from the ten-position schedule. It
   separates the shared values that will survive the whole call from
   those rebuilt inside a batch. The 29 batches use at most 144
   temporary product blocks each.
#. During packing, output blocks 144 through 270 and 271 through 397
   hold the two sets of retained values. Blocks 0 through 143 hold a
   temporary product. A separate 487-block buffer collects the output
   forms. Reconstructing the final output is safe after the last batch
   consumes the retained inputs.
#. ``confirmation_trials.run`` skips existing validated receipts.
   Otherwise the driver executes the plan, times both methods, replays
   the output and records validation. The JSON contains no raw output
   matrices.
#. ``check_confirmation_trials.summarize`` pairs times by round and
   writes per-seed and pooled rows. See :doc:`experiments` for an
   independent calculation of the headline percentage.

A separate experiment with nine coordinates
--------------------------------------------

The six-coordinate program and the 27-row program share a pointwise
idea. Neither uses the D2 schedule. For the largest nine-coordinate run
we fixed two of the coordinates to keep the scratch arrays small. The
kernel still visits dense addresses and writes zeros at dead points.
That explains why the projected arithmetic count in
:doc:`reference/omissions` is a different quantity from executed work.

.. csv-table:: Stored measurements for all four methods
   :file: ../matrix-multiplication/nine-trials/summary.csv
   :header-rows: 1

``nine_over_method`` is a median of ratios. Larger values mean a slower
nine-coordinate call. Order 192 is a ternary correctness check. The
other orders use three Gaussian pairs. At 3072 the within-round ratio
against six was 10.02. Excluding the pair that encountered elevated
memory pressure gives 9.97. Separate stage timings in ``nine-profile/``
introduce command boundaries and do not belong in the pooled medians.

For additional formulas and earlier controls see the
`research archive <https://github.com/sashakolpakov/t-two/blob/main/RESEARCH.md>`_.
