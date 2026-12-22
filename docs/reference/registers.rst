.. Generated from manuscript/balanced-products.tex by docs/generate.py

.. _registers:

12. One split in GPU registers
==============================

A different way to recover larger batches is to keep a binary digit inside each GPU work group. Compare two choices of the outer tensor, :math:`\mathsf S^3` and :math:`\mathsf G=\mathsf S\otimes\mathsf B`, using exactly the same inner kernel. Denote these full products by :math:`R_S,R_G`. The six-label grid is a separate algorithm. Here we use the balanced order-four tensor from Appendix :ref:`A <cert>`. Set :math:`n=8m=16h` with :math:`32\mid m`. The outer maps pack respectively 343 and 336 pairs of side :math:`m` in seven batches. Each packed pair represents one ordinary product.

Contraction.
^^^^^^^^^^^^

Index the rows and columns of a packed matrix by :math:`(i,a,p)`, where :math:`0\le i<m/16`, :math:`a\in\{0,1\}` and :math:`0\le p<8`. The middle bit is the binary digit. One 32-lane SIMD group owns two consecutive :math:`i` values and two consecutive column values :math:`j`. For each of the :math:`m/16` inner indices it takes the four :math:`8` by :math:`8` fragments of the left matrix at each :math:`i`, and the analogous right fragments at each :math:`j`. Apply the five input additions in each such set. For each of the four :math:`(i,j)` pairs, accumulate seven matrix products in separate registers. Finally use the eight output additions once per pair. Linearity of the output map interchanges it with summation over inner indices. The ordered Strassen identity then proves correctness of the contraction. The realized layout pairs two horizontally adjacent fragments for each vector load. It is checked by a device permutation probe before each trial.

.. container:: theorem

   **Theorem 12**. With the same transmitted data format, charging repeated input maps and an initial addition into every zero accumulator, the two represented operation counts are

   .. math::

      R_S=h^2\left(\frac{40131}{8}h+9440\right),\qquad
       R_G=h^2(4914h+15320).

   Thus :math:`R_G` saves arithmetic for :math:`h\ge58` in this family. Its fractional saving is strictly below :math:`1/49` and tends to :math:`1/49`.

.. container:: proof

   *Proof.* For each of :math:`b=343,336` packed pairs respectively, the seven :math:`h`-side products cost :math:`14h^3` under the stated charge. Each input form is recomputed across :math:`m/32` groups on the other axis. The added cost of this digit is :math:`(10m/32+8)h^2`. The outer maps cost :math:`Lm^2` in total with :math:`L=1674,3158` respectively. Thus

   .. math:: R=h^2\left[b\left(\tfrac{117}{8}h+8\right)+4L\right].

   Subtraction gives :math:`h^2(819h/8-5880)` and the indicated bound. ◻

At :math:`n=8192`, the bills are :math:`675\,761\,094\,656` for :math:`R_S` and :math:`663\,561\,961\,472` for :math:`R_G`. Relative to :math:`\mathsf S^3` with classical leaves of side 1024 the latter saves 10.08%. Relative to :math:`R_S` it saves 1.81%. The standard four-level MPS schedule costs :math:`647\,257\,915\,392` under the classical leaf convention. It shares input sums and has a smaller arithmetic bill, but writes and reads the next level of packed results. The kernel counts refer to the scalar circuits. They are not hardware instruction counts.

Measurements on the Apple M5.
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

We timed eight methods in the same runs. The table gives medians of 24 complete GPU intervals per cell in milliseconds. The :math:`\mathsf S^j` columns use MPS leaves after :math:`j` standard splits and :math:`P_8` is the 2455-product version from Section :ref:`10 <aggregation>`.

.. container:: center

   +-----------+--------+---------------------+---------------------+---------------------+-------------+-------------------+-------------+-------------+
   | :math:`n` | MPS    | :math:`\mathsf S^2` | :math:`\mathsf S^3` | :math:`\mathsf S^4` | :math:`P_8` | :math:`\mathsf G` | :math:`R_S` | :math:`R_G` |
   +===========+========+=====================+=====================+=====================+=============+===================+=============+=============+
   | 4096      | 82.44  | 77.99               | 73.31               | 94.13               | 95.84       | 73.25             | 74.27       | 74.51       |
   +-----------+--------+---------------------+---------------------+---------------------+-------------+-------------------+-------------+-------------+
   | 6144      | 326.28 | 263.46              | 241.61              | 288.58              | 284.07      | 237.45            | 235.93      | 231.63      |
   +-----------+--------+---------------------+---------------------+---------------------+-------------+-------------------+-------------+-------------+
   | 8192      | 848.52 | 617.65              | 558.82              | 602.06              | 599.63      | 540.83            | 536.76      | 530.94      |
   +-----------+--------+---------------------+---------------------+---------------------+-------------+-------------------+-------------+-------------+

The next percentages compare :math:`R_G` with :math:`R_S` on identical register schedules. Time savings are medians of within-round fractions :math:`1-T(R_G)/T(R_S)`, multiplied by 100. At 4096 the separate medians reverse the paired ordering. A win means strictly less GPU time in that round.

.. container:: center

   +-----------+------------------+-----------+------------+-------+-------------------+-------------------+
   | :math:`n` | operations saved | GPU saved | wall saved | wins  | error :math:`R_G` | error :math:`R_S` |
   +===========+==================+===========+============+=======+===================+===================+
   | 4096      | 1.57%            | 1.59%     | 1.65%      | 15/24 | 3.300             | 4.657             |
   +-----------+------------------+-----------+------------+-------+-------------------+-------------------+
   | 6144      | 1.73%            | 2.07%     | 2.16%      | 16/24 | 4.017             | 5.670             |
   +-----------+------------------+-----------+------------+-------+-------------------+-------------------+
   | 8192      | 1.81%            | 1.23%     | 1.25%      | 14/24 | 4.625             | 6.531             |
   +-----------+------------------+-----------+------------+-------+-------------------+-------------------+

The errors are the largest measured relative Frobenius errors in units of :math:`10^{-6}` over the three inputs at each size. At 8192 the input-wise paired GPU savings were :math:`1.41\%`, :math:`0.64\%`, :math:`1.33\%`. Relative to :math:`\mathsf S^3`, :math:`R_G` saved :math:`3.35\%` in paired GPU time. Relative to :math:`\mathsf G` with MPS leaves, it was :math:`0.11\%` slower by the paired measure and won 11 of 24 rounds. Neither comparison demonstrates a large speed advantage.

Seeds were :math:`n` plus 184177, 501103 and 764411. Each Gaussian input pair used one serial queue, one shared buffer pool, a full warmup per method and eight rounds balancing positions and immediate predecessors as in Section :ref:`10 <aggregation>`. Both times include all packing, multiplication and reconstruction. The wall interval also covers command creation, submission and waiting. Precision was real FP32 throughout, with fast math and reduced precision disabled. We checked every warmup entry against FP64 at the same tolerance and obtained exact agreement on a separate ternary fixture of order 512. Trials share a single device and ordinary system load. A CPU replay of earlier records overlapped part of the third 8192 timing session. No concurrent GPU test was run. The register schedule was chosen using separate development runs. The data are descriptive. Run ``check_register_trials.py`` with NumPy to check the maps, shader bills, trial records and paired summaries.
