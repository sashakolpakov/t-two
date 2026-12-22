.. Generated from manuscript/balanced-products.tex by docs/generate.py

.. _aggregation:

10. Larger leaves by pairing two products
=========================================

The full cycle operates on small leaves. To expose native products of larger order we use a different circuit derived by grouping the six labels. The resulting two-product identity is the classical trilinear aggregation of disjoint products :ref:`[5] <bib-pan>`, Section 9. Here we give the reduction, the signed corrections and the comparison with the same native leaf calls.

From six labels to three.
^^^^^^^^^^^^^^^^^^^^^^^^^

In the proof of Section :ref:`7 <sixcase>`, group the expansion by the three omitted own bits :math:`a`. Each odd group cancels. In an even group the surviving codes are :math:`c` and its bitwise complement, both diagonal triples. Put :math:`u_s=(s,a_s)` and name the other labels :math:`x,y,z` in slot order. The two omission triples are

.. math::

   ((u_0,y),(u_1,z),(u_2,x)),\qquad
    ((z,u_0),(x,u_1),(y,u_2)).

Keep just these two codes in each slot. A mixed choice still vanishes. The :math:`u_s` indices pair as ordinary matrix indices and can be absorbed into the inner blocks. The positive product has row, inner and column indices :math:`(z,x,y)` and the negative orientation has :math:`(x,y,z)`. We can reindex the two independent products separately. In the new circuit each of :math:`x,y,z` occurs in a fixed slot in both orientations, respectively the left input, right input and test. Use the difference :math:`e_i-e_0` in this common slot and the copy :math:`e_j` in the other active slot, with ordinary unweighted summation. The pairing is :math:`\delta_{ij}`. In a mixed choice exactly one of the three indices appears in its common slot alone and sums to zero. This change of sections uses the restriction to two codes.

Evaluation with ordered blocks.
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For two independent products :math:`AB,UV` of :math:`t` by :math:`t` blocks of side :math:`k`, let :math:`x,y,z` range over :math:`1,\ldots,t`. Form

.. math::

   D_{xyz}=(A_{zx}+U_{xy})(B_{xy}+V_{yz}),\qquad
    R_{xy}=U_{xy}B_{xy}.

The two outputs are

.. math::

   \begin{aligned}
    (AB)_{zy}
    &=\sum_x D_{xyz}
       -\Big(\sum_x(A_{zx}+U_{xy})\Big)V_{yz}-\sum_xR_{xy},\\
    (UV)_{xz}
    &=\sum_y D_{xyz}
       -A_{zx}\Big(\sum_y(B_{xy}+V_{yz})\Big)-\sum_yR_{xy}.
   \end{aligned}

Direct expansion cancels all undesired terms without commuting factors. The three correction arrays are the faces :math:`x=0,y=0,z=0` respectively. Two zero coordinates annihilate an entire slot. Hence the cost per pair is :math:`t^3+3t^2` block products. For each input, use :math:`t^3` ordinary sums, :math:`2t(t-1)` additions for the margins and :math:`t^2` joins. Each output costs :math:`t^2(t-1)` reductions, :math:`2t^2` subtractions and :math:`t(t-1)` additions for its margin of :math:`R`. This gives :math:`(4t^3+10t^2-6t)k^2` linear operations per pair.

A choice of outer products.
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use one Strassen step at :math:`n=2tk`. Compute :math:`p_1` by another :math:`\log_2 t` standard steps. Pair :math:`(p_2,p_3),(p_5,p_4),(p_6,p_7)`. These independent uses of the identity give a hybrid algorithm, with all seven exterior forms evaluated once. The Metal schedule stores :math:`U,B` and the four relevant margins, then streams one :math:`z` slice with :math:`t^2+2t` batched products at a time. Each block entry belongs to a single thread when the contributions overlap. For :math:`t=8` there are :math:`343+3\cdot704=2455` products and :math:`10746k^2` map operations. At :math:`n=16k` the three arithmetic bills are

.. math::

   \begin{array}{ll}
    \text{three standard levels, side }2k &k^2(5488k+5324),\\
    \text{three pairs and one remainder, side }k &k^2(4910k+8291),\\
    \text{four standard levels, side }k &k^2(4802k+10469).
    \end{array}

Thus the paired circuit beats three levels in this model for every integer :math:`k\ge6`, but four levels cost less for :math:`k\ge21`. These comparisons fix the depth of each control.

Practical measurements.
^^^^^^^^^^^^^^^^^^^^^^^

All six methods used the same native MPS multiplication, row-major FP32 inputs and final output. Write :math:`P_t` for the paired algorithm. The equal leaf comparisons are :math:`P_4` with :math:`\mathsf S^3` and :math:`P_8` with :math:`\mathsf S^4`. For the latter pair the outer scheduling and the routine for :math:`p_1` are also shared. The three-level control uses the fused pack and reconstruction of the earlier large-leaf experiment. Each row gives median GPU milliseconds for full products.

.. container:: center

   +-------+--------+---------------------+---------------------+-------------+---------------------+-------------+
   | Order | MPS    | :math:`\mathsf S^2` | :math:`\mathsf S^3` | :math:`P_4` | :math:`\mathsf S^4` | :math:`P_8` |
   +=======+========+=====================+=====================+=============+=====================+=============+
   | 4096  | 72.94  | 68.66               | 68.57               | 89.79       | 83.72               | 82.51       |
   +-------+--------+---------------------+---------------------+-------------+---------------------+-------------+
   | 6144  | 313.48 | 240.23              | 217.86              | 271.17      | 282.14              | 268.48      |
   +-------+--------+---------------------+---------------------+-------------+---------------------+-------------+
   | 8192  | 806.11 | 590.04              | 538.11              | 649.48      | 591.50              | 587.64      |
   +-------+--------+---------------------+---------------------+-------------+---------------------+-------------+

At 8192 the arithmetic cost of :math:`P_8` is :math:`661\,182\,480\,384`, 10.41% lower than :math:`\mathsf S^3` and 2.15% higher than :math:`\mathsf S^4`. The paired GPU time of :math:`P_8` was 10.56% higher than :math:`\mathsf S^3` (three wins in 18), 0.30% lower than :math:`\mathsf S^4` (11 wins) and 25.22% lower than direct MPS (16 wins). The three input-wise savings against :math:`\mathsf S^4` were :math:`-0.27\%,0.73\%,3.85\%`, so the small median does not establish a consistent advantage. The largest relative errors for :math:`P_8,\mathsf S^4,\mathsf S^3` were respectively below :math:`3.82\cdot10^{-6},6.53\cdot10^{-6},4.61\cdot10^{-6}`. At 4096 direct MPS also beat :math:`P_8` by the paired comparison.

Protocol for both follow-up experiments.
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

We used one Apple M5 and Gaussian FP32 operands with NumPy seeds :math:`n+236731,n+652921,n+891377`. Within each input and experiment, one serial queue and one allocation pool served all methods. Each method ran once as a warmup and then once in each round. A balanced order put each method once in every position and each ordered pair of neighbors together once. This gives four rounds per input for the hardware leaf experiment and six for the MPS experiment. Each measurement spans a complete row-major product including transforms and assembly. The same GPU and submission clocks, precision settings and full warmup checks as above apply. In the hardware experiment the output buffer can temporarily hold an input star before the final output pass. We check every entry against FP64. Both experiments also gave exact results on the integer fixture of order 512. The two experiments used identical input bytes at 8192 and separate schedules. Time ratios pair calls only within the same experiment and round.

Run ``check_pair_faces.py`` for the restriction, correction terms and operation counts. Run ``check_cycle_trials.py`` with NumPy to regenerate the execution plans, source and input hashes and the paired comparisons.
