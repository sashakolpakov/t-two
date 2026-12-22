Read and repeat a GPU experiment
=================================

The confirmation run compares two complete resident FP32 products of
order 10240 on an Apple M5. D2 and HS2 are names for fixed schedules.
The suffix 2 is the requested loop unroll factor.

* **D2** keeps 127 shared blocks per input and rebuilds the other 360
  within each batch of the cyclic LITA schedule.
* **HS2** takes three outer Strassen steps. It keeps the full packed
  right operand of an outer group and processes two 640-row strips of
  the left operand and output.

Both use the same register multiplication kernel, including an inner
Strassen step. The 1975 MiB D2 storage calculation counts its own
buffers. The 1993.25 MiB measured pool accommodates either program.
System, compiler and verification memory are additional.

Recover the headline result
---------------------------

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
   full inner dimension. The relative Frobenius norm must be below
   :math:`2\cdot10^{-4}`. The largest D2 error was almost five times
   the largest HS2 error. The check applies to the tested inputs.

``vm_samples``
   System memory pressure rose in the first and third trials. Both
   remain in the table. There are three independent input pairs and
   eight repeated rounds per pair. The sample contains no other device.

Repeat the fixed test
---------------------

Use an Apple silicon Mac with Metal and Xcode command line tools.
The archived audit checks the original M5 configuration. A different
device can require changes to device-specific checks. Leave several
GiB available for validation and temporary files. Use a disposable
clone with the NumPy environment from :doc:`verification` active.

.. code-block:: bash

   work=$(mktemp -d)
   git clone https://github.com/sashakolpakov/t-two.git "$work/t-two"
   cd "$work/t-two/matrix-multiplication"
   mv confirmation-trials published-confirmation
   python -B confirmation_trials.py
   python -B check_confirmation_trials.py

Existing validated files are skipped on restart. Each seed draws
standard normal FP32 panels of 128 rows with NumPy's default generator,
first all of A, then all of B. A fresh run should reproduce the protocol.
The times can change even on the same machine.

Other controls
--------------

At 8192, :doc:`reference/metal` compares the same small leaf routine
and then changes the stopping depth. At 10240,
:doc:`reference/batches` includes direct MPS and seven other methods.
The larger-pool cyclic program is a separate schedule. Its time
cannot be combined with the confirmation times to infer a direct
D2 comparison with MPS.

CUDA and the cost of moving blocks
----------------------------------

The CUDA experiment keeps the two outer schedules. It uses row-major
FP32 maps and batched cuBLAS in place of the Metal leaves. A third
method calls cuBLAS directly. TF32 is disabled for all three methods.
Each input pair contributes one round for each of the six orders.

At 10240 the cyclic program saves about 17 ms in multiplication and
spends about 23 ms extra on the maps. Scaling every block by two gives
eight times the leaf arithmetic for four times the map entries.
At 20480 the cyclic program saves about 10% of total time against
two-strip Strassen on each of two RTX A6000 cards. This experiment
allows the buffer pool to grow with the order.

From the matrix-multiplication directory, regenerate the schedules
and verify the records without running CUDA.

.. code-block:: bash

   python3 -B check_cuda_trials.py
   python3 -B check_cuda_scaling.py

The `CUDA protocol <https://github.com/sashakolpakov/t-two/blob/main/matrix-multiplication/cuda-trials.md>`_
gives the timings, seeds, memory requirements and commands for new runs.
