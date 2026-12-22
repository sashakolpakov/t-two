.. Generated from manuscript/balanced-products.tex by docs/generate.py

.. _twoinner:

16. Two binary digits in one register tile
==========================================

A single :math:`32\times32` output tile has sixteen :math:`8\times8` fragments. The previous program used four independent seven-product digits for every 16 positions of the contraction. In 32 positions it thus used 56 fragment products. A tensor square takes only 49. This raises a storage question, since a direct expansion also needs 49 persistent accumulators. We give a realization with 28.

Seeding the second contraction
------------------------------

Number the seven products from one in the order of Section 1. For :math:`p=(p_1,\ldots,p_7)` define

.. math::

   T=p_1+p_3+p_4,\qquad
    D(p)=(T+p_7,p_3+p_5,p_2+p_4,T+p_6).

In the usual output order this is :math:`(C_{11}+C_{12},C_{12},C_{21},C_{22}+C_{21})`. The decoder costs six sums, followed by two differences to restore the original coordinates. We apply :math:`D` independently on both digits and restore the two coordinates only after both applications.

Index the sixteen fragments by a high and low quadrant, each in row order. Each two-bit row and column address has its most significant bits in the high quadrant. On both inputs take :math:`S` from Section :ref:`15 <horizontal>` in the low quadrant. In the high quadrant take

.. math:: H(a,b,c,d)=(a,u,v,w)=(a,a+b,c+d,a+d).

These maps act on separate digits and commute. Each is invertible. To distinguish the slots we use the same letters afresh in each column of the following table. The entries are four-vectors indexed by the low quadrant.

.. container:: center

   ==== =============== =================== =================
   Pass High products   Left forms          Right forms
   ==== =============== =================== =================
   I    :math:`1,3,4`   :math:`w,a,w-a`     :math:`w,u-w,v-w`
   II   :math:`7,5,2,6` :math:`u-w,u,v,v-w` :math:`v,w-a,a,u`
   ==== =============== =================== =================

.. container:: theorem
   :name: twopass

   **Theorem 20**. There is a two-pass evaluation with 28 persistent fragment accumulators per SIMD group, 49 fragment multiply-accumulates and 66 fragment additions per 32 contraction positions. Closing the result in the original coordinates takes 54 further fragment additions per output tile.

.. container:: proof

   *Proof.* Write :math:`P_i` for the vector of seven low product accumulations at high index :math:`i`, summed along the whole contraction. Pass I needs :math:`3\cdot7=21` accumulators. Form :math:`T=P_1+P_3+P_4` componentwise overwriting :math:`P_1`. Keep :math:`P_3,P_4` and copy :math:`T` once. Start the four pass II vectors at :math:`(T,P_3,P_4,T)` in the displayed order. Adding their products gives exactly the four high :math:`D` coordinates in each low channel. This uses linearity and the fact that the same low product index refers to the same decoder in all high channels. Apply :math:`D` on each of the four remaining seven-vectors. The output operations so far number :math:`2\cdot7+4\cdot6=38`. Restoring each of the two digits takes :math:`4\cdot2=8` differences.

   Each input requires three nontrivial high forms on four low coordinates and three further low forms on seven high groups. This gives :math:`12+21=33` additions per side. The seven directions of Section :ref:`15 <horizontal>` are pairwise nonproportional. The 49 ordered tensor products are also pairwise nonproportional, since proportional nonzero pure tensors are proportional factor by factor. Sixteen initial forms can therefore save at most sixteen of the 49 directions. This proves minimality of 33 for these input forms when the basis is supplied. ◻

This peak counts accumulation vectors only. Operands, temporary values and any compiler spills are extra. Pass I reads two high groups in the left operand and three in the right. Pass II reads three and four respectively. The total is twelve groups instead of eight. A single pass can instead use :math:`S` on both digits, spend the same 66 input additions, keep all 49 accumulators, and close with :math:`7\cdot6+4\cdot6+16=82` additions.

A comparison allowing 128-wide stops
------------------------------------

Let :math:`k=4t` be the block side of an order-:math:`b` lift. Each operand is transformed in two stages, first within adjacent columns of fragments and then in high quadrants. In the second stage :math:`H` uses the diagonal partner for the last entry. In the implementation the lanes hold four adjacent columns from two rows differing in the high bit. Thus the group contains every partner required in both stages. Counting even the discarded sums costs :math:`4n^2` for the two raw inputs at :math:`n=bk`. If done in per-product packing, the charge becomes :math:`4R_bk^2`. By the commutation of Section :ref:`15 <horizontal>` either placement gives the same real product.

For the two-pass circuit the complete price at :math:`n=bk` is

.. math::

   (L_b+4b^2)k^2+
    R_bt^2\left(98t+66\lceil t/8\rceil+54\right).

It includes an addition for each multiplication. Twenty-one of the 49 accumulations start at zero and the rest start at previous sums. For a single pass replace 54 by 82. The two-pass cost drops further if we restore the two digits at the final output after applying the outer linear decoder. Then replace 54 by 38 and :math:`4b^2` by :math:`6b^2`. The implementation tested below restores in registers.

.. container:: center

   +-----------+--------------+---------------------+-----------------------+--------------------+
   | :math:`n` | In registers | After outer decoder | :math:`n^2F_{128}(n)` | In-register saving |
   +===========+==============+=====================+=======================+====================+
   | 8192      | 504344281088 | 503892869120        | 491528110080          | :math:`-2.61\%`    |
   +-----------+--------------+---------------------+-----------------------+--------------------+
   | 9216      | 683541135360 | 682917232640        | 700156493568          | :math:`2.37\%`     |
   +-----------+--------------+---------------------+-----------------------+--------------------+
   | 10240     | 900642177024 | 899805937664        | 960768793600          | :math:`6.26\%`     |
   +-----------+--------------+---------------------+-----------------------+--------------------+

Here six standard levels with all intermediate maps free attain the tabulated lower bound at each order. At 8192 the two-pass bill exceeds that reference.

.. container:: theorem

   **Theorem 21**. At every integer order from 10240 the two-pass construction with register restoration saves at least :math:`3.58\%` against every tree of Lemma :ref:`15 <largefloor>` with :math:`m=128`. Deferring restoration gives at least :math:`3.67\%`. The candidate contractions also have length at least 128.

.. container:: proof

   *Proof.* Choose :math:`r` so :math:`q=n/2^r\in[10240,20480)` and apply :math:`r` exterior Strassen levels. On the four successive intervals with endpoints

   .. math:: 10240,\quad 14312,\quad 15360,\quad 16224,\quad 20480

   choose :math:`b=20,28,30,32`, respectively. Use the ranks and map prices in Theorem :ref:`18 <horizontalscaling>` and let :math:`k=\max(512,4\lceil q/(4b)\rceil)`. We charge only useful scalar positions of partial panels, including each actual multiplication’s addition into its accumulator. Put :math:`K=\max(512,q/b+4)` and :math:`\lambda=7/4`. In this interval

   .. math:: F_{128}(q)=\lambda^6\min\{q/32-1,\lambda\max(255,q/64-1)\}.

   As :math:`k` is a multiple of four, :math:`\lceil k/32\rceil\le k/32+7/8`. Charging the exterior levels at most :math:`6(bk)^2` after normalization by :math:`7^r` gives the following bound on the ratio to the tree price,

   .. math::

      \frac{K^2\big[L_b+u b^2+R_b(425K/256+v/64)\big]}
            {q^2F_{128}(q)} ,
       \qquad (u,v)=(10,447)\ \text{or}\ (12,383).

   The two pairs correspond to register and deferred restoration. On a sloping part the numerator divided by :math:`q^3` decreases, while :math:`F_{128}(q)/q` increases. On the plateau the bound is decreasing for constant :math:`K` and convex for affine :math:`K`, being a positive combination of :math:`q,1,1/q,1/q^2` in the latter case. The two corners of :math:`F_{128}` are 14312 and 16384. Include the corner 16256 of :math:`K` for :math:`b=32`. At the resulting ten endpoints, counting both choices where :math:`b` changes, the exact upper ratios are at most :math:`0.9642` and :math:`0.9633`, respectively. The rational checks, a check of all :math:`16^3` coefficients and a replay of the emitted fragment arithmetic are in ``two_pass_digit.py``. ◻

.. _step128:

Improving the uniform bound by changing the outer order
-------------------------------------------------------

The preceding result concerns the same outer ranks as in the 256-wide comparison. At the lower stop of 128 there is another option. Increase the outer order and use one register digit. This saves more arithmetic in a uniform guarantee. It may require a much larger number of separate outer products.

.. container:: theorem

   **Theorem 22**. Against every tree of Lemma :ref:`15 <largefloor>` with :math:`m=128`, one can save at least :math:`8.79\%` from order 7168 with the repeated register panel charges, or :math:`11.09\%` if the two input maps of the last digit are each evaluated once. From order 229376 the respective guarantees are :math:`22.92\%` and :math:`24.86\%`. Every final contraction in the proposed circuits has length at least 128.

.. container:: proof

   *Proof.* Choose :math:`r` with :math:`q=n/2^r\in[7168,14336)`. Below :math:`r` exterior standard levels take an order-:math:`b` lift as in the table, with :math:`k=\max(256,2\lceil q/(2b)\rceil)` and :math:`h=k/2`. Charge :math:`2(bk)^2` for the input basis. For :math:`P=\lceil h/16\rceil` or :math:`P=1` the normalized ratio is at most

   .. math::

      \frac{(L_b+8b^2)k^2+R_b h^2(14h+6P+8)}
            {q^2 F_{128}(q)}.

   This includes the exterior price bound :math:`6(bk)^2`. When :math:`P=1` the seven input forms are stored and reused. The price still charges the first addition into zero in every dot product. No claim about the cost of storing these forms is assumed.

   .. container:: center

      +----------------------+-----------+--------+-------------------------------+----------+--------+
      | Range of :math:`q`   | :math:`b` | Checks | Limiting :math:`q` from right | Repeated | Stored |
      +======================+===========+========+===============================+==========+========+
      | :math:`[7168,7584)`  | 28        | 8      | 7560                          | 13.17%   | 15.26% |
      +----------------------+-----------+--------+-------------------------------+----------+--------+
      | :math:`[7584,8100)`  | 30        | 9      | 8040                          | 9.30%    | 11.50% |
      +----------------------+-----------+--------+-------------------------------+----------+--------+
      | :math:`[8100,14336)` | 32        | 98     | 8192                          | 8.79%    | 11.09% |
      +----------------------+-----------+--------+-------------------------------+----------+--------+

   The last columns round savings down. The numerator is constant between consecutive multiples of :math:`2b` and the denominator is increasing. At the left endpoint and each such multiple :math:`x` in the interval use :math:`k=\max(256,2+2\lfloor x/(2b)\rfloor)`. This gives the price immediately to the right and also covers the point itself. The exact checks in ``floor_128.py`` therefore suffice for all real :math:`q` in the interval, without rounding the lower bound to a grid.

   For :math:`r=5a+s`, :math:`0\le s<5`, substitute :math:`a` exterior order-32 lifts for :math:`5a` standard levels as in Theorem :ref:`18 <horizontalscaling>`. The same endpoints give :math:`bk/q\le80/79`. After extracting :math:`(14186/16807)^a` the normalized surcharge is bounded above by

   .. math::

      \frac{101979}{14186-1024}
             \left(\frac{80}{79}\right)^2 \frac{1}{F_{128}(7168)}
         <0.0011.

   At :math:`n\ge32\cdot7168` we have :math:`a\ge1`, giving the two larger percentages. The resulting upper ratio tends to zero. ◻

These outer orders are arithmetic alternatives. The GPU comparison uses the order-20 schedule with its measured data layout.

Sharing signed paths in the outer tensor
----------------------------------------

There is a separate optimization available before changing the inner digit. In the order-:math:`2d` program number each run of twelve ordinary directed path terms from zero. For :math:`i=0,1,2` put :math:`j=i+1\bmod 3`. The following four indices make a path.

.. math:: i,\quad 3+i,\quad 9+j,\quad 6+j .

On its three consecutive edges numbered :math:`e=0,1,2`, the two forms in slot :math:`e-i\bmod3` agree up to signs :math:`-,+,-`, respectively. The path stays within one batch. We verified this by comparing the signed gate identifiers on each tape for :math:`d=8,9,10`. These are all the proportionalities for the given programs. Indeed, evaluating on two fixed integer inputs gives a different rational ratio for each distinct unsigned wire, with all denominators nonzero. The equalities follow from the gate identifiers alone.

Thus every slot has :math:`p=3d(d-1)` pairs. No output pair also shares an input form. Store just one copy of each input form up to sign. Each vertex has degree at most two, so it has a singleton slot. Flipping that singleton if necessary makes the product of the three signs positive. For any terms with the same test wire the only contribution needed is now

.. math::

   A_1 B_1 + A_2 B_2
      = [\,A_1\ \ A_2\,]\begin{bmatrix}B_1\\B_2\end{bmatrix}.

The implementation continues the seven fragment accumulations across both contractions, then reconstructs once. This preserves the real identity and can change floating-point rounding.

For :math:`d=10` the 3990 terms use 3720 distinct wires per slot. For :math:`k=512` each whole block occupies one MiB. Two fewer input writes, one fewer product write and one fewer adjoint read per pair save :math:`4p=1080` MiB of explicit array accesses in a complete product. This excludes routing information. The 32-wide leaf still reads both input arrays repeatedly. Counting those reads as well, the explicit volume drops from 154670 to 153590 MiB, or just :math:`0.70\%`. The maximum batch size stays at 144, so no pool reduction follows. Relative to C2, removing the paired output addition and one reconstruction saves :math:`p(k^2+8(k/2)^2)` arithmetic operations, giving :math:`988524314624` in all. The signed checks and routing are in ``path_coalescing.py`` and ``path_metal.py``.

Screening the prepacked kernels
-------------------------------

We first isolated the register stage on one Apple M5. A batch of 32 pairs at side 512 and a batch of six at side 1280 each used six balanced rounds, with the same Gaussian FP32 inputs for each method at its respective side. Each variant received its own precomputed input layouts. The times therefore exclude all basis changes on the inputs, the outer maps and the final external scatter. They are diagnostic batch times. Each warmup and post-timing replay agreed byte for byte. Against an FP64 product on all entries the largest relative Frobenius error over the individual matrices was below :math:`1.59\cdot 10^{-6}`.

.. container:: center

   ======================= ============== ============ =============
   Leaf                    Unroll request 512 batch ms 1280 batch ms
   ======================= ============== ============ =============
   One digit               1              4.535        7.540
   One digit               2              4.071        7.673
   Square, raw forms       1              4.545        7.909
   Square, :math:`S,S`     1              4.429        7.182
   Two passes, :math:`S,H` 1              4.265        7.276
   Two passes, :math:`S,H` 2              4.135        7.790
   ======================= ============== ============ =============

Here and below ms columns give separate medians. At side 1280 the single-pass square on precomputed bases wins five of the six pairs against the first row, but the median paired saving is only :math:`0.71\%`. At side 512 it takes :math:`4.09\%` longer than the second row in paired comparisons. This motivates testing the square on both sides of a complete comparison, including the standard Strassen controls that use the larger blocks.

Pricing complete products at order 10240
----------------------------------------

Use the same FP32 register microtile on both sides. Three outer standard levels give 343 products at :math:`k=1280` and the cyclic schedule gives 3990 at :math:`k=512`. The one-digit schedules retain the original input basis. In both square rows, form the new basis in packing for the standard tree and at the raw input maps for the cyclic schedule.

.. container:: center

   +----------------------------------+--------------+-------------------+------------------+
   | Construction                     | Cyclic       | Standard Strassen | Arithmetic saved |
   +==================================+==============+===================+==================+
   | One register digit               | 988736651264 | 1318879232000     | 25.03%           |
   +----------------------------------+--------------+-------------------+------------------+
   | Single-pass square               | 902472597504 | 1202059468800     | 24.92%           |
   +----------------------------------+--------------+-------------------+------------------+
   | Two passes vs single-pass square | 900642177024 | 1202059468800     | 25.08%           |
   +----------------------------------+--------------+-------------------+------------------+

The first two rows match the register algorithm. The last compares two choices of schedule for the square. The contraction lengths in both square rows are 128 for the cyclic and 320 for the standard construction. For a different comparison, six standard levels under the classical stop convention cost :math:`978210534400`, so the cyclic two-pass saving is only :math:`7.93\%`. Seven such levels cost :math:`869032262400` and are cheaper by arithmetic count. The percentage depends on the stated comparator.
