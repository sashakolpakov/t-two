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
   * - How does one optional split change the guarantee?
     - ``networks/weighted-bound.json``
     - ``networks/weighted_bound.py``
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
   * - Which two schedules ran on fresh M5 inputs?
     - ``confirmation_trials.py``
     - ``check_confirmation_trials.py``
   * - Did the same M5 result recur?
     - ``networks/hexagon-replay/``
     - ``networks/hexagon_replay.py --check``
   * - What do the ten-block circuits cost?
     - ``networks/hexagon_masks.py``
     - ``networks/hexagon_bounds.py``
   * - How do the ten-block circuits compare with HS2 and the paths?
     - ``networks/hexagon_masks_metal.py``, ``networks/hexagon_paths_metal.py``, ``networks/masked_pairs_cuda.py``
     - ``networks/check_masked_pairs.py``
   * - What happens on dense order-three products?
     - ``networks/dense_pairs_metal.py``, ``networks/dense_pairs_cuda.py``
     - ``--check`` on each script
   * - How does D2 compare with HS2 alone on CUDA?
     - ``networks/d2_pairs_cuda.py``
     - ``networks/d2_pairs_cuda.py --check``
   * - How much does the change of means save over HS2?
     - ``networks/fused-pairs-a6000.json``
     - ``networks/fused_pairs_cuda.py --check``
   * - How does D2 compare with direct MPS?
     - ``networks/live_metal.py``
     - ``networks/m5_trials.py --check``
   * - How are the block masks packed?
     - ``networks/structured_metal.py``
     - ``networks/structured_cubes.py``
   * - How do the same circuits run on CUDA?
     - ``networks/structured_cuda.py``
     - ``networks/check_blocks.py``
   * - Which disjoint cubes can we pack?
     - ``networks/structured_cubes.py``
     - ``networks/mask_tradeoffs.py``
   * - How is the equilateral rule evaluated?
     - ``networks/triangle_metal.py``, ``networks/triangle_cuda.py``
     - ``networks/triangle.py``, ``networks/triangle_cuda.py``
   * - Does the thirteen-product result repeat?
     - ``networks/confirm_thirteen.py --device``
     - ``networks/confirm_thirteen.py``
   * - What if both inputs are tridiagonal?
     - ``networks/band_metal.py``, ``networks/band_cuda.py``
     - ``networks/band_cuda.py``
   * - How are the outer maps ported to CUDA?
     - ``cuda_schedule.py``
     - ``check_cuda_schedule.py``
   * - How do larger leaves affect the result?
     - ``cuda_scale.py``, ``cuda_large.py``
     - ``check_cuda_scaling.py``
   * - Does the CUDA result recur on another input?
     - ``networks/live_cuda.py``
     - ``networks/check_cuda_replay.py``
   * - What does a change of means cost?
     - ``networks/fused.cu``, ``networks/large.py``
     - ``networks/verify.py --mode gpu``

Walk through the M5 confirmation
--------------------------------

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
   independent calculation of the original two-method saving.

Two-method tests on masked inputs
----------------------------------

``networks/hexagon_masks.py`` generates the ten-block paths and the
signed products. Each batch owns two block rows. For every group
the script expands the gates and checks the exact coefficient of
each path. A group has at most sixty products. Three arrays of sixty
FP32 blocks take 720 MiB at side 1,024 and 2,880 MiB at side 2,048.
Both implementations reuse space in the original pool.

On the M5, ``networks/hexagon_masks_metal.py`` divides temporary
storage between three buffers while preserving the total. On CUDA,
``networks/masked_pairs_cuda.py`` reuses a flat allocation across
methods. Both programs produce the entire dense output, including
explicit zeros. See :ref:`hexagon-masks` for the matching controls.

What changes in the three-way comparisons?
-------------------------------------------

On Metal, ``networks/live_metal.py`` verifies the original plan and
shaders, then adds direct MPS as a third method. All three methods
use the same input and output buffers. The driver shuffles all six
method orders per input.

On CUDA, ``cuda_schedule.py`` translates the outer maps to scalar
row-major addressing. Each multiplication stage becomes a batch of
cuBLAS products. D2 uses 3,990 squares of side :math:`n/20`.
HS2 uses two strips of 343 rectangular products, each multiplying
an :math:`n/16` by :math:`n/8` matrix by an :math:`n/8` square.
The final Metal register split is specific to that implementation.
The direct CUDA baseline passes the whole matrix pair to cuBLAS.

The portable driver ``networks/live_cuda.py`` packages the plans,
kernels and original source hashes for all four orders. Its
``--check-plan`` mode verifies those exports without a GPU.
:doc:`verification` lists the separate checks for the recorded times.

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
