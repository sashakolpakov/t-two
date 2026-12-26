Verify the results without a GPU
================================

.. _single-file:

One file for the GPU experiments
--------------------------------

Download :download:`t-two-repro.pyz <../matrix-multiplication/networks/t-two-repro.pyz>`
and its :download:`SHA-256 checksum <../matrix-multiplication/networks/t-two-repro.pyz.sha256>`
to a writable directory. Python 3.11 or newer can check the archive
offline with the standard library. Give every run a fresh output directory.

.. code-block:: bash

   shasum -a 256 -c t-two-repro.pyz.sha256
   python3 -B -S t-two-repro.pyz verify --output tables

The verifier checks the weighted certificate, plans, D2 and block
comparisons, 42 selected-grid comparisons and the traffic calibration.
For the :download:`paper <../manuscript/harmonic.pdf>`, start with
``tables/selected/confirm.csv`` for Sections 20.20–20.21 and
``tables/latest-hs2.csv`` for Section 18.

.. _verify-confirm:

Replay the 72 main rounds
~~~~~~~~~~~~~~~~~~~~~~~~~~

The :ref:`main series <fresh-grid>` includes a separately timed pair for
each of two controls at each order. The directory ``tables/selected/``
contains six summaries in ``confirm.csv``, 18 per-input comparisons in
``confirm-seeds.csv`` and the 72 pairs of times in ``confirm-rounds.csv``.
The three ``confirm-*.json`` records contain the schedules, input hashes,
both clocks, FP64 errors and full-output hashes.

With NumPy, the ``inputs`` command regenerates all 18 input hashes
on the CPU. Allow up to 1,600 MiB per array. We observed different
streams on the M5 and the x86-64 Linux host even with the same
NumPy version. The first 8 MiB are checked before a live confirmation
builds its map bank. Offline verification uses only Python.

The archived runs used two 48 GiB RTX A6000 cards, NumPy 2.4.4,
CuPy 14.3.0 and CUDA runtime 12.9. Allow 64 GiB of available host
RAM and 7 GiB of temporary storage for the dense map bank. The
largest dense kernel requests 81,600 bytes of dynamic shared memory
per block. The cycle needs 70,848 bytes. Grid workspaces for 16,384,
20,480 and 32,768 take 26.87, 37.84 and 29.51 GiB respectively.
Allow extra device space for arrays, validation and libraries.

The first command checks the archive and prints the selected orders.
The next two test the generator locally or on the SSH host. The three
timing commands use distinct output paths. Replace the SSH host and
working directory with your own. The final command checks the returned
cycle records offline.

.. code-block:: bash

   python3 -B -S t-two-repro.pyz cuda --suite confirm --dry-run
   python3 -B t-two-repro.pyz inputs
   python3 -B t-two-repro.pyz inputs --ssh user@host --remote-dir t-two
   python3 -B t-two-repro.pyz cuda --suite confirm --orders 16384 --gpu 0 --output check-dense
   python3 -B t-two-repro.pyz cuda --suite confirm --orders 20480 --gpu 1 --output check-large
   python3 -B t-two-repro.pyz cuda --suite confirm --orders 32768 --gpu 0 --ssh user@host --remote-dir t-two --output check-cycle
   python3 -B -S tables/selected-grids.pyz --check confirm --orders 32768 --results check-cycle

Omit ``--orders`` to run all three on one card. Use the same order list
when verifying a subset. Exact replays require matching input and FP32
output hashes for every method. Library and hardware changes can break
this check despite a small FP64 error. Timings and winners can change.

The :download:`packaged SSH replay <../matrix-multiplication/networks/repro/runs/confirm-ssh/confirm.csv>`
repeated the cycle on card 0. Its 24 rounds reuse the same three inputs
and are exported separately to ``tables/confirm-ssh/``. The verifier
checks that the digests match and the timing samples differ.

.. _verify-hs2:

Reproduce the Section 18 comparisons
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :ref:`complete HS2 table <latest-hs2>` has twelve comparisons,
four at each device and order. The ``source`` column in
``tables/latest-hs2.csv`` names the input table relative to
``matrix-multiplication/networks/``. The default suite runs D2 against
two-strip Strassen. Use ``--suite masks`` for the three masked products.
Keep all default inputs for the complete comparison. The Metal host
needs NumPy and the macOS developer tools.

.. code-block:: bash

   python3 -B t-two-repro.pyz metal --output metal-pairs
   python3 -B t-two-repro.pyz metal --suite masks --output metal-masks
   python3 -B t-two-repro.pyz cuda --output cuda-pairs
   python3 -B t-two-repro.pyz cuda --suite masks --output cuda-masks

The complete CUDA mask results use both inputs at both orders.
The earlier :download:`one-input package check <../matrix-multiplication/networks/repro/runs/a6000-masks/summary.csv>`
tested the command at 10,240. It adds no samples to Section 18.

.. _original-prefix:

Earlier dense schedule and stage diagnostics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`prefix comparisons <../matrix-multiplication/networks/bridge/grid/leaf10/prefix.csv>`
pair the selected grid with the same fused depth-eleven Strassen
control as the first sweep. Four balanced rounds use the tuning seed
20261222 and four use 20261223. The :download:`separate stage times <../matrix-multiplication/networks/bridge/grid/leaf10/prefix-stages.csv>`
use just the tuning seed, with two calls each for the original kernels,
the fused kernel and the fused kernel with reordered prefixes. Look for
``prefix.csv`` and ``prefix-stages.csv`` in ``tables/selected/``.
The raw records for :download:`16,384 <../matrix-multiplication/networks/bridge/grid/leaf10/prefix-16384.json>`
and :download:`20,480 <../matrix-multiplication/networks/bridge/grid/leaf10/prefix-20480.json>`
include the full-output hashes and method order in each round.

.. code-block:: bash

   python3 -B t-two-repro.pyz cuda --suite prefix --orders 20480 --output dense-local
   python3 -B t-two-repro.pyz cuda --suite prefix --orders 16384 --gpu 1 --ssh user@host --remote-dir t-two --output dense-remote

Omit ``--orders`` to run both on one device. The large dense prefixes
use the same memory limits as the :ref:`main series <verify-confirm>`.
At 20,480 the input and output arrays occupy another 4.69 GiB.

The runner requires the original input hashes and each method's own
output hashes. A different random stream or floating-point implementation
can fail this check even when the FP64 error is small. A successful
run writes both CSVs and a JSON record per order. To check the local
example again without a GPU, run the following from
``matrix-multiplication/networks/`` in a checkout, using the path to
the returned directory.

.. code-block:: bash

   python3 -B -S bridge/grid/leaf10/check.py --check dense-local --orders 20480

See :ref:`the stage comparison <dense-prefix>` for interpretation.

.. _original-tiled:

Earlier cycle comparisons and counters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Open ``tables/selected/tiled-pairs.csv`` for the three
:ref:`earlier cycle controls <tiled-cycle>`. Stage measurements and
model tests are in ``tiled-stages.csv`` and ``tiled-transfer.csv``.
The :download:`raw timings <../matrix-multiplication/networks/bridge/grid/traffic/tiled-events.json>`
and :download:`counter observations <../matrix-multiplication/networks/bridge/grid/traffic/tiled-counters.json>`
come from separate executions. These runs used seeds 20261222 and
20261223, including the tuning input.

These commands run the tiled cycle locally and over SSH. Use
``--suite projection`` for the preceding schedule in Section 20.19.
Both use order 32,768, two fixed seeds, and four balanced rounds
per seed and control. The CUDA host needs NumPy, CuPy, cuBLAS and
a 48 GiB GPU with at least 70,848 bytes of dynamic shared memory
per block for tiling. Use ``--gpu`` to select a device.

.. code-block:: bash

   python3 -B t-two-repro.pyz cuda --suite tiled --output fresh
   python3 -B t-two-repro.pyz cuda --suite tiled --ssh user@host --remote-dir t-two --output remote

Compare ``fresh/tables/tiled-pairs.csv`` with the archived pairs.
Each control has its own paired timings on the same two inputs.
The first seed also served for tuning. The grid won against the
fused Strassen tree and the preceding projection. Direct paths won
all eight rounds against the grid. Setup and numerical checks are
outside the timers.

SSH needs a writable remote directory. The client transfers the archive,
runs it in a temporary subdirectory there and retrieves the results.
See the :download:`package guide <../matrix-multiplication/networks/repro/README.md>`
for remote environments, memory and diagnostic flags.

The :download:`two-input SSH repeat <../matrix-multiplication/networks/repro/runs/tiled/tiled-events.json>`
reused this earlier setup. Find its :download:`paired results <../matrix-multiplication/networks/repro/runs/tiled/tables/tiled-pairs.csv>`
under ``tables/selected-ssh/``. Every output digest matched. Run
``python3 -B -S bridge/test_package.py`` from
``matrix-multiplication/networks/`` to check this repeat separately
from the main three-input series and the traffic calibration.

Check a new run and its optional counters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The first command below needs only the returned timings and Python.
Use the exported ``tables/selected-grids.pyz`` or download the
:download:`standalone runner <../matrix-multiplication/networks/bridge/selected-grids.pyz>`
and its :download:`checksum <../matrix-multiplication/networks/bridge/selected-grids.pyz.sha256>`.
The second command needs the timing GPU, CUPTI 12.9, CUDA headers,
g++ with C++17 and permission to read counters. Use ``--card`` to
match the timing device. The third checks the corresponding output
hashes and regenerates the :ref:`model comparison <traffic-calibration>` offline.

.. code-block:: bash

   python3 -B -S tables/selected-grids.pyz --check tiled --events fresh/tiled-events.json --output checked
   python3 -B tables/selected-grids.pyz --run tiled-traffic --events fresh/tiled-events.json --output profile
   python3 -B -S tables/selected-grids.pyz --check tiled --events fresh/tiled-events.json --counters profile/tiled-counters.json --output checked-profile

Checks from the checkout
------------------------

Clone the repository and run the examples from the indicated directories.
The archived checks used Python 3.14.6 and NumPy 2.4.4. Keep assertions
enabled. The ``-B`` flag avoids writing bytecode and leaves assertions on.

.. code-block:: bash

   git clone https://github.com/sashakolpakov/t-two.git
   cd t-two/matrix-multiplication
   python3 -B check_printed.py
   python3 -B cycle_bound.py | cmp - cycle-bound.json
   python3 -B -S networks/weighted_bound.py | cmp - networks/weighted-bound.json

The first check expands every wire in :doc:`reference/circuit` and compares
all 4096 trace coefficients. The second enumerates the 24,573 orders in
the base interval, tests the worst ratios and checks the factor 48/49
needed to continue the induction. The third command checks the
:ref:`weighted grid <weighted-guarantee>` on the same finite interval,
including the choice of top split, the three map prices and the
induction constants. ``cmp`` compares the generated bytes
with the published file and prints nothing on success.

.. tip::

   In Bash or Zsh use ``set -o pipefail`` so a failure in the Python
   process is visible even if a later command succeeds. To inspect the
   numerical results run the Python command alone.

Audit the recorded experiments
-------------------------------

From the same directory create a separate environment for the numerical
checks. These commands need neither Metal nor CUDA.

.. code-block:: bash

   python3 -m venv /tmp/t-two-audit
   source /tmp/t-two-audit/bin/activate
   python -m pip install numpy==2.4.4
   python -B check_grid_paper.py
   python -B check_cycle_gpu.py | cmp - cycle-gpu/summary.csv
   python -B check_nine_trials.py | cmp - nine-trials/summary.csv
   python -B check_wide_trials.py | cmp - wide-trials/summary.csv
   python -B check_confirmation_trials.py | cmp - confirmation-trials/summary.csv

The grid check independently scans all :math:`4^9` patterns of ordinary
and exceptional coordinates. It checks the coefficients printed in
:doc:`reference/omissions`. The trial audits rebuild the plans and
check the saved evidence. Start with the final command if the 10.83%
claim is your main interest.

M5 and CUDA comparisons
-----------------------

Use the same directory and NumPy environment. These checks cover several
experiments with different inputs and clocks.

.. code-block:: bash

   python -B networks/hexagon_replay.py --check | cmp - networks/hexagon-replay/summary.csv
   python -B networks/hexagon_masks.py
   python -B networks/hexagon_bounds.py | cmp - networks/hexagon-bounds.csv
   python -B networks/check_masked_pairs.py
   python -B networks/hexagon_masks_metal.py --check
   python -B networks/hexagon_paths_metal.py --check
   python -B networks/dense_pairs_metal.py --check
   python -B networks/dense_pairs_cuda.py --check
   python -B networks/d2_pairs_cuda.py --check
   python -B networks/fused_pairs_cuda.py --check
   python -B networks/pair_report.py
   python -B networks/check_blocks.py
   python -B networks/confirm_thirteen.py
   python -B networks/band_cuda.py
   python -B networks/triangle_cuda.py
   python -B networks/m5_trials.py --check | cmp - networks/m5-summary.csv
   python -B check_cuda_trials.py
   python -B check_cuda_scaling.py
   python -B -S networks/cuda_crossover.py --check
   python -B networks/check_cuda_replay.py
   python -B -S networks/cuda_accuracy.py --check
   python -B networks/verify.py --mode gpu

* ``hexagon_replay.py`` checks that the :ref:`two M5 sessions <m5-two>`
  match on inputs, compiled plans, execution order and output bytes.
  ``hexagon_masks.py`` verifies the three sets of gates for the
  :ref:`ten-block products <hexagon-masks>`. The next command verifies
  the :ref:`arithmetic bounds <hexagon-arithmetic>`.
* ``check_masked_pairs.py`` reconstructs the two-method tables for
  both devices from the raw clocks. The two Metal audits check the
  M5 programs and the masked input stream.
* The next four scripts check separate two-method trials. The first
  two cover the dense order-three formulas on Metal and CUDA. The
  last two cover D2 and the change of means against HS2 on CUDA.
* ``pair_report.py`` checks the combined two-method viewer and table
  across 26 comparisons and 424 paired rounds.
* ``check_blocks.py`` rebuilds the :ref:`circuit comparisons <block-results>`
  from the two devices’ timings and compares them with the saved CSV.
  It uses the recorded one-step FP32 differences to restore both input
  streams. The local generator must reproduce one of the two streams.
* ``confirm_thirteen.py`` checks the three new pairs for the 13-product
  circuit. With no output argument ``band_cuda.py`` checks the saved
  tridiagonal-by-tridiagonal cases on both devices. The same convention
  applies to ``triangle_cuda.py`` for the two thirteen-product formulas.
* The M5 check covers the block circuits and the direct MPS comparison.
  This longer CPU replay needs an environment that reproduces the Apple
  input hashes. The original two-method confirmation is checked separately
  above.
* The next three commands audit the original CUDA sweep. The first two
  regenerate sources and pair the individual rounds. The third checks
  the offline HTML view against the original and replay records.
* The CUDA replay checks the additional input against the original
  plans. Its six rounds per order are separate from the original 66.
* ``cuda_accuracy.py`` verifies the offline error-budget explorer against
  five saved records with centered Gaussian inputs.
* The last command checks 38 CUDA records for the grid, change of means
  and stress experiments. They contain 28 distinct input pairs because
  several tests reuse inputs. See :ref:`mean-change` for one example.

For the graph recovery, scan decoder and order-three formulas, install
SymPy and SciPy in that environment and run

.. code-block:: bash

   python -m pip install sympy scipy
   python -B networks/mask_tradeoffs.py | cmp - networks/mask-tradeoffs.csv
   python -B networks/verify.py --mode math
   python -B networks/check_structure.py
   python -B networks/scan_inverse.py
   python -B networks/order_three_dictionary.py --discover

The mask check verifies the gate coefficients, the packing counts
and the independent-noise scores. The final command solves the
linear program from the supplied dictionary.
The exact certificate can also be checked without an optimizer by
omitting ``--discover``.

Go deeper
---------

.. code-block:: bash

   python -B -S check_wide_lift.py
   python -B check_direct_graph.py
   python -B check_cuda_schedule.py
   python -B -m unittest test_strip_cyclic
   python -B check_direct_trials.py --held | cmp - half-trials/held.csv

* **Lift.** Verify the order-18 and order-20 identities with integer
  arithmetic. The order-20 case covers 64 million trace coefficients.
* **Packing.** Compare the 7980 generated input expressions at each
  tested order. Preserving the order of operands matters in FP32.
* **CUDA maps.** Use a C++ compiler to exercise selected tile positions
  in the exported maps with scalar products.
* **Addresses.** Run the regression cases for the strip generator,
  including deliberately invalid destinations.
* **Selection.** Reconstruct the development comparison in which one
  input is withheld and the other two determine the chosen settings.

If a check fails
----------------

A source digest mismatch means the current implementation differs from
the one named in the record. Compare commits and rerun from the commit
that produced the evidence. Changing the digest would discard the link
between the measurement and the program. A missing receipt usually means
a partial checkout or a fresh run in the archive directory. Keep those
two sets of files separate.

The original output arrays are temporary. Auditing hashes and recomputing
statistics cannot establish the error of a newly executed kernel.
See :doc:`experiments` and the :download:`hardware instructions <../REPRODUCING.md>`
to repeat the numerical tests.
