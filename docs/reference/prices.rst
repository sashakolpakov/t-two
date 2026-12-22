.. Generated from manuscript/balanced-products.tex by docs/generate.py

8. What can be compared at order 8192?
======================================

Exact arithmetic.
^^^^^^^^^^^^^^^^^

For :math:`c=6` and :math:`c=5` the minimizing depth in Theorem :ref:`3 <depth>` is 10. Both bounds are attained by full uniform trees with classical side-eight leaves, since :math:`8192/2^{10}=8`. At :math:`t=32`, :math:`k=4` the cycle has :math:`R=1\,517\,767\,301`, :math:`L=1\,680\,764\,293` and no nonunit scales. The unpadded bill is

.. math:: C(32,4)=112R+16(3L+R-2048^2)=274\,883\,791\,728 .

This saves 27.52% against standard Strassen and 23.90% against Winograd, rounding to nearest. Even separately, variable products fall by 32.84% and linear operations by 24.24% against the unit-price optimal standard tree.

.. container:: center

   +------------------+------+-------------------+-------------------+-----------------+
   | Formula          | Leaf | Variable products | Linear operations | Total           |
   +==================+======+===================+===================+=================+
   | Standard         | 8    | 144 627 327 488   | 234 616 753 984   | 379 244 081 472 |
   +------------------+------+-------------------+-------------------+-----------------+
   | Winograd         | 8    | 144 627 327 488   | 216 605 446 912   | 361 232 774 400 |
   +------------------+------+-------------------+-------------------+-----------------+
   | Cycle and binary | 8    | 114 579 981 824   | 162 150 494 272   | 276 730 476 096 |
   +------------------+------+-------------------+-------------------+-----------------+
   | Cycle            | 4    | 97 137 107 264    | 177 746 684 464   | 274 883 791 728 |
   +------------------+------+-------------------+-------------------+-----------------+

Equal side-eight leaves.
^^^^^^^^^^^^^^^^^^^^^^^^

Take :math:`t=16`, :math:`k=16`, so :math:`q=512`, :math:`R=31\,969\,861` and :math:`L=37\,919\,685`. Apply a standard binary digit to each point. The following factorization lets six additions run before grid expansion. On a row-major tuple :math:`(a,b,c,d)` prepare the two sums :math:`(u,v)` in the indicated slot, retaining :math:`a,d`. Then put :math:`h=a+d`. Use the output test paired entrywise with the result.

.. math::

   \begin{array}{c|c|c}
    & (u,v) & \text{seven forms}\\ \hline
    A &(c+d,a+b)&(h,u,a,d,v,u-h,v-h)\\
    B &(a+b,c+d)&(h,a,u-h,v-h,d,u,v)\\
    Z &(a+c,b+d)&(h,u-h,v,u,v-h,d,a)
   \end{array}

These give precisely the displayed standard Strassen products and their coefficients. The two preliminary sums in each slot act on the binary digit only. They commute with the cycle maps on the other digits by :math:`(M\otimes I)(I\otimes F)=M\otimes F`, with identity sizes chosen to fit. The preliminary maps are square and their transposes cost the same. The remaining three additions per slot, plus three for transposing the test, cost 12 per point position. Thus the total with identical classical leaf size to the reference is

.. math::

   16^2(3L+R-q^2)+6(8192/2)^2+8^2 R(12+7\cdot15)
    =276\,730\,476\,096.

The 27.03% reduction includes sharing those preliminary sums. Giving the reference a discount for sharing can reduce the margin. For example the 12-addition model gives a lower bound of :math:`343\,221\,467\,328`, against which this bill saves 19.37%. The 24.17% uniform statement specifically uses the 18-addition standard family.

Changing arithmetic prices.
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Keep the :math:`t=32` cycle fixed and price variable products at :math:`p` with additions at one. Against standard Strassen with its depth reoptimized, the two endpoint comparisons are

.. math::

   \begin{array}{c|r|r|r}
    p &\text{optimal depth}&\text{standard bill}&\text{cycle bill}\\ \hline
    1/2 &9&299\,182\,525\,184&226\,315\,238\,096\\
    8 &12&1\,272\,995\,769\,308&954\,843\,542\,576
   \end{array}

Both bounds from Theorem :ref:`3 <depth>` are attained. The cycle bill is at most :math:`0.7565` times the standard minimum at both endpoints. For each fixed reference tree the difference between :math:`0.7565` times its cost and the cycle cost is affine in :math:`p`, hence nonnegative throughout :math:`[1/2,8]`. Minimizing over trees proves at least 24.35% savings on that interval at order 8192. A scalar price ratio alone does not account for machine throughput or data access.

The measured pair has side-1024 leaves.
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Theorem :ref:`1 <small>` gives the following counts for the two actual schedules used in a six-method experiment on one Apple M5. Times are marginal medians of 24 GPU calls, in milliseconds.

.. container:: center

   =================== ============= ============== ================ ======
   Formula             Leaf products Map operations Total operations GPU ms
   =================== ============= ============== ================ ======
   :math:`\mathsf S^3` 343           1 755 316 224  737 982 545 920  538.88
   :math:`\mathsf G`   336           3 311 403 008  724 513 587 200  512.78
   =================== ============= ============== ================ ======

The operation saving is 1.8251%. The median of the 24 *within-round* time savings :math:`1-t_{\mathsf G}/t_{\mathsf S^3}` is 3.25% on the GPU and 3.27% from submission through completion. The paired statistic retains the round matching lost in the marginal medians. The two fresh Gaussian input pairs gave 11 wins each in 12 GPU rounds. Including 32 earlier rounds with the same two shaders in a four-method design yields 49 wins in 56 pairs and a 2.32% median GPU saving.

In the six-method design, the seed offsets were 381719 and 573047 plus the order. The same resident real FP32 inputs, MPS arithmetic settings, serial queue and memory pool served every method. Reduced precision and fast math were disabled. Each method occupied each position twice per input, and each ordered neighbor pair occurred twice within rounds. The GPU clock ran from command-buffer start to end, including packing, all products and reconstruction. Submission time also included encoding and the wait for completion. Compilation, generation, I/O and checking were outside the clocks. Each first warmup output passed the full panelwise FP64 check at relative Frobenius tolerance :math:`2\cdot10^{-4}`. Repeated calls on one device share thermal and scheduling conditions.

There is an arithmetic ceiling for optimizing only the maps. Write :math:`P=1024^2(2\cdot1024-1)` and :math:`S=737\,982\,545\,920`. Even free maps would save only :math:`1-336P/S=2.274\%` at the same classical leaf price. A 24% cut would require at most :math:`\lfloor0.76 S/P\rfloor=261` such leaves. This ceiling applies to arithmetic, with no timing implication. No six-torsor kernel was timed in these trials. In particular the trials cannot attribute a gap to memory traffic.

Verification.
^^^^^^^^^^^^^

Run ``cycle_bound.py`` for the cancellation records, cost polynomials, binary coefficients, complete finite band and price endpoints. Run ``check_printed.py`` for the order-four extension. The script ``measured_counts.py`` reads the native records, verifies the two represented schedules’ counts and recomputes their paired summaries. All three use only the Python standard library.
