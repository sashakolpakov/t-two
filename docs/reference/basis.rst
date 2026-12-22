.. Generated from manuscript/balanced-products.tex by docs/generate.py

.. _horizontal:

15. Carrying a register basis through the product
=================================================

The same linear change can serve all the products of a lift. This also gives a way to control the loss from padding when the outer order does not divide the matrix size. We separate the identities, the scalar counts, and the programs that reached the device.

Three additions per input group
-------------------------------

In either operand write four fragments as :math:`(a,b,c,d)` in row order. Use the invertible basis change

.. math:: S(a,b,c,d)=(a,u,v,d)=(a,a+b,c+d,d).

The two middle entries are horizontal sums. Put :math:`w=a+d`. The left and right maps of the standard seven-product digit, written separately in these local variables, become

.. math::

   L=(w,v,a,d,u,v-w,u-w),\qquad
    R=(w,a,u-w,v-w,d,u,v).

Indeed :math:`v-w=c-a` and :math:`u-w=b-d`. Each list takes three additions or subtractions once :math:`S` is available. This is minimal for these seven prescribed forms with four precomputed scalar inputs, even allowing free nonzero rescaling. The seven forms on either side have distinct projective directions. Four starting forms can supply at most four directions, and each linear gate adds at most one. The minimization concerns the register stage alone.

Take a lift of order :math:`b` with :math:`R_b` products on blocks of side :math:`k=2h` and outer price :math:`L_b k^2`. Let :math:`S_k` act on disjoint two by two groups of positions. The device pairs horizontal and vertical neighbours in the grid of eight by eight fragments, retaining the same coordinate inside each fragment. Algebraically one can choose any such paired indexing compatible with the split. For each input map :math:`M` we have

.. math::

   (I_{R_b}\otimes S_k)(M\otimes I_{k^2})
       =(M\otimes I_{k^2})(I_{b^2}\otimes S_k).

Both sides equal :math:`M\otimes S_k`. Thus the same group of seven products can consume either the sums formed while packing each product, or the transforms of sums formed once at the raw inputs. These identities are exact over the reals. Reassociation can change the rounded values.

For the 16-wide panels of Theorem :ref:`16 <retainedwide>`, write :math:`P=\lceil h/16\rceil`. The price after forming the new basis is

.. math:: D_b(k)=L_b k^2+R_b h^2(14h+6P+8).

Every multiply-accumulate charges two operations. In a scalar arithmetic circuit only the middle entries of :math:`S` need additions. The Metal programs add the horizontal neighbour on *every* lane and then select the appropriate half. We charge this larger price throughout. The complete prices and savings from the original panel schedule are

.. container:: center

   =========== ======================= ========================
   Placement   Price                   Operations saved
   =========== ======================= ========================
   Per product :math:`D_b(k)+2R_b k^2` :math:`R_bh^2(4P-8)`
   Raw inputs  :math:`D_b(k)+2b^2 k^2` :math:`4R_bh^2P-2b^2k^2`
   =========== ======================= ========================

In particular the second placement saves another :math:`2(R_b-b^2)k^2` without changing the variable multiplication count. At 10240, the raw price is :math:`972211093504` against :math:`988736651264` before the change. Six standard levels with final width 160 cost :math:`978210534400`. The arithmetic ordering of these two schedules has therefore reversed. This comparison does not quantify the cost of shuffles or memory accesses.

A uniform comparison with large classical stops
-----------------------------------------------

.. container:: theorem
   :name: horizontalscaling

   **Theorem 18**. Against every tree of Lemma :ref:`15 <largefloor>` with :math:`m=256`, there are panel circuits saving at least :math:`2.03\%` at every integer order from 8192, :math:`6.76\%` from 9216 and :math:`10.36\%` from 10240. From 327680 onward the saving is at least :math:`24.27\%`. More precisely, for :math:`n\ge10240` and :math:`a=\lfloor\log_{32}(n/10240)\rfloor` the cost ratio is at most

   .. math:: \left(\frac{14186}{16807}\right)^a(0.8964+0.000754).

   The candidate circuits have final contracted lengths at least 256.

.. container:: proof

   *Proof.* First take :math:`r=0`, :math:`q=n` below 10240, and otherwise choose :math:`r` so that :math:`q=n/2^r\in[10240,20480)`. Use the following lift at :math:`bk` with :math:`k=\max(512,2\lceil q/(2b)\rceil)`, the basis at the raw inputs and :math:`r` standard exterior levels. Each starting price includes any repeated gates in the indicated batches for orders 16, 18 and 20. We charge full unbatched maps at higher bases. Take each interval closed at the left and open at the right. In particular :math:`q=9216` uses :math:`b=18` and :math:`q=10240` uses :math:`b=20`, including after exterior rescaling.

   .. container:: center

      ========= ========================== =========== =========== ======
      :math:`b` Endpoints for :math:`q`    :math:`R_b` :math:`L_b` Saving
      ========= ========================== =========== =========== ======
      16        8192, 9216                 2234        16457       2.03%
      18        9216, 10240                3028        22187       6.76%
      20        10240, 14324               3990        29111       10.36%
      28        14324, 15360               9838        70965       13.83%
      30        15360, 16224               11880       85539       10.61%
      32        16224, 16320, 16384, 20480 14186       101979      10.36%
      ========= ========================== =========== =========== ======

   Let :math:`\delta={\bf1}_{b\le18}` and :math:`K=\max(512,(q-\delta)/b+2)`. The sharper rounding bound in the first two rows uses integral :math:`q`. The last row includes the range where padding to :math:`32\cdot512` is necessary. Dividing as in Theorem :ref:`16 <retainedwide>`, the ratio to the free-map lower bound is at most

   .. math::

      \frac{K^2}{q^2 F_{256}(q)}
       \left[L_b+(8-6\delta)b^2+
       R_b\left(\frac{115K}{64}+\frac{109}{32}\right)\right].

   Indeed :math:`6\lceil k/32\rceil\le6k/32+90/16`, the basis costs :math:`2(bk)^2`, and the standard levels contribute at most :math:`6(1-\delta)(bk)^2` after normalization. The same endpoint argument applies. The first sloping interval for :math:`F_{256}` now starts at 8192, where depth five first reaches width 256. When :math:`K=512` is constant the ratio decreases. The table rounds each minimum saving down.

   For larger orders write :math:`r=5a+s`, :math:`0\le s<5`. Replace the outermost :math:`5a` standard levels by :math:`a` order-32 lifts. In particular the :math:`s` remaining standard levels and the inner lift are unchanged. Write :math:`R=14186`, :math:`L=101979` and :math:`\gamma=R/7^5`. The cost below the new levels is multiplied by :math:`\gamma^a` relative to the preceding schedule. At :math:`m_0=2^s bk` their own maps cost

   .. math::

      Lm_0^2\sum_{i=0}^{a-1}R^i1024^{a-1-i}
         =Lm_0^2\frac{R^a-1024^a}{R-1024}.

   The free-map lower bound is :math:`7^r q^2F_{256}(q)`. Consequently the extra ratio after factoring out :math:`\gamma^a` is bounded by

   .. math::

      \frac{L}{R-1024}
       \left(\frac47\right)^s
       \left(1-\left(\frac{1024}{R}\right)^a\right)
       \frac{(bk/q)^2}{F_{256}(q)}
       \le\frac{L(512/507)^2}{(R-1024) F_{256}(10240)}
       <0.000754 .

   Here :math:`bk/q\le512/507` since the two possible bounds are :math:`1+2b/q` when :math:`q\ge510b`, and :math:`16384/16224` for the short constant portion. In the first case :math:`1+2/510<512/507`. For :math:`a=0` the surcharge vanishes. For :math:`a\ge1` the first step alone gives the last percentage claimed, and the upper bound tends to zero. All the endpoint and tensor checks are in ``basis_bounds.py``. ◻

This is an arithmetic comparison with a specified minimum stop. It leaves unrestricted Strassen trees, data movement and device speed outside the assertion.

.. _tworow:

Embedding only the final pair
-----------------------------

For products that do not divide evenly, we can use different rectangles in the rank terms. This construction requires partial panels. Its advantage over regular padding is small once both methods use the horizontal basis.

Take :math:`b=2d`, :math:`K=2\lceil n/(2b)\rceil`, :math:`k=K-2` and assume :math:`n=bk+4m` with integral :math:`0<m<d`. In each of the three index spaces the first :math:`k` local positions have :math:`b` labels each. The last two positions have :math:`2m` labels each. Each pair of positions has equal width. At index :math:`j` for :math:`j=0,1,2`, list the elements of :math:`\mathbb Z/d` starting at :math:`j\min(m,\lfloor d/3\rfloor)` and advancing by one. Form classes :math:`G_1,\ldots,G_m` with the first :math:`m-1` elements as singletons and all remaining elements in the last class. Let :math:`r_i` be the first element of :math:`G_i`. For a label :math:`v` let :math:`e_v^0,e_v^1` be its two standard vectors in the two halves of dimension :math:`d`. Use :math:`b\times 2m` matrices with columns

.. math::

   U_j=\left[\left(\sum_{v\in G_i} e_v^1\right)_i\,\middle|\,
                         (e_{r_i}^0)_i\right],\qquad
    V_j=\left[(e_{r_i}^1)_i\,\middle|\,
                     \left(\sum_{v\in G_i} e_v^0\right)_i\right].

Their columns satisfy :math:`V_j^\mathsf{T}U_j=I_{2m}`. Apply these matrices only at the last two positions, extending by identities on all earlier positions. Denote the resulting matrices by :math:`\widehat U_j,\widehat V_j`.

.. container:: lemma

   **Lemma 19**. In the trace form with cyclic slots :math:`X_j`, apply the order-:math:`b` lift to :math:`\widehat U_j X_j\widehat V_{j+1}^\mathsf{T}`, with subscripts modulo three. In each term and each index, delete its last pair of positions if either of its two incident linear forms vanishes there. This procedure still recovers the full product. It also works with the basis :math:`S` applied to :math:`X_0,X_1` before embedding and the corresponding three-gate maps used at the last split. The test slot :math:`X_2` retains its original basis.

.. container:: proof

   *Proof.* The three dual pairings cancel in the trace. Each removed coordinate contributes zero to every scalar summand it touches. A row form on the last pair is tested by applying the factor map to every column of :math:`U_j` times every unrestricted opposite coordinate. A column form uses :math:`V_j` in the other incident slot. These tests suffice since the ordinary positions retain all labels. Zero extend the retained block products and transpose the test map as usual. If :math:`Z` is the resulting padded output, pairing against arbitrary :math:`X_2` gives :math:`\widehat V_0^\mathsf{T}Z\widehat U_2=X_0X_1`. The intermediate :math:`Z` need not equal the uncropped output. Embeddings act identically on both positions of any pair. Every deletion preserves entire pairs, so the commutation with :math:`S` still holds on each retained rectangle. ◻

For retained dimensions :math:`2a,2h,2c`, charge a term

.. math:: 14ahc+3ah\lceil c/16\rceil+3hc\lceil a/16\rceil+8ac .

Charge :math:`2n^2` for the raw basis, :math:`L_b K^2` for every full unbatched outer map position, and :math:`2(d-m)(bK+n)` for decoding. The latter first reduces rows across :math:`bK` columns, then columns across :math:`n` rows. In each of the two last positions one class needs :math:`d-m` additions. Embedding uses only copies and zero fills. For the coordinate control replace :math:`G_i` by :math:`\{r_i\}` without changing the representatives. It has no decoding additions. The uniform control uses all :math:`K` positions in every term. It too can form the basis at cost :math:`2n^2` by pairing the padded boundary consistently. For orders :math:`20,22,26` the unbatched values of :math:`L_b` are :math:`29089,37319,58145`.

.. container:: center

   +-----------+-----------+-----------+-----------+------------------------+---------------------------+---------------------+
   | :math:`n` | :math:`b` | :math:`k` | :math:`m` | Uniform with :math:`S` | Coordinate with :math:`S` | Dual with :math:`S` |
   +===========+===========+===========+===========+========================+===========================+=====================+
   | 8192      | 20        | 408       | 8         | 500685419628           | 500447778708              | 500375831876        |
   +-----------+-----------+-----------+-----------+------------------------+---------------------------+---------------------+
   | 9216      | 22        | 418       | 5         | 693493664112           | 691800858976              | 691212065426        |
   +-----------+-----------+-----------+-----------+------------------------+---------------------------+---------------------+
   | 10240     | 26        | 392       | 12        | 897074683444           | 896944902208              | 896924976832        |
   +-----------+-----------+-----------+-----------+------------------------+---------------------------+---------------------+

Thus only :math:`0.062\%,0.329\%,0.017\%` of the uniform price is saved by using the dual projections and cropping. Relative to six standard levels, the savings are :math:`0.46\%,3.23\%,8.31\%`. Seven standard levels cost :math:`448237219840,635608181952,869032262400` respectively, below all three proposed prices. Both reference depths use shorter final products. For example at 8192 the minimum final contracted lengths are 204 for the dual construction, 128 for six standard levels and 64 for seven.

The first version used 32 positions instead of two and the original five-addition input maps. Although it saved up to :math:`15.42\%` against rounding every block to a multiple of 32, just allowing uniform partial panels was cheaper in every case. The comparison above includes this alternative and uses the three-addition maps on both sides. Run ``restricted_width.py`` for the 32-position comparison and ``thin_basis.py`` for the two-position one. The latter also checks entire nonsymmetric integer examples with one ordinary pair and one final pair, at orders 72, 64 and 100. Neither rectangular variant was timed on the GPU.

Which change improved a complete GPU product?
---------------------------------------------

We ran eight real FP32 implementations at 8192 on one Apple M5. Each used a :math:`32\times32` register tile, one serial queue, the same 2037 MiB pool, resident inputs and fast math disabled. All packing, products and reconstruction were included. GPU time uses the command buffer timestamps. The second clock runs from command buffer creation through completion. Both exclude compilation, host input staging and validation.

RS streams three standard Strassen levels with a fourth split in registers. RS2 changes the compiler unroll request from one to two. RSB also puts :math:`S` in the packing stage. RG2 makes the same unroll request as RS2 but replaces two outer levels by the balanced rank-48 digit. Cyclic uses the seven-shift order-sixteen program of Section :ref:`13 <planes>` with early input layout. C2 takes Cyclic with the twofold unroll request and a new ordering of the suffix and reconstruction maps. CB and CF use C2 with :math:`S` at packing and at the original inputs respectively.

For each scalar map we tried two schedules. Emit dependencies of stores in their original order, or repeatedly choose a store with fewest additional input loads, resolving ties in source order. Choose the smaller peak number of simultaneously live scalar names and try advancing eight independent loads, retaining the original peak as a ceiling. We checked that every statement occurs once, that dependencies are respected and that buffer offsets fit. This accounts for source variables only. The compiler chooses physical registers and actual unrolling.

.. container:: center

   ====== ==== ============ ====== ===================== ===========
   Method Leaf Operations   GPU ms Rel. error            Wins vs RS2
   ====== ==== ============ ====== ===================== ===========
   RS     512  675761094656 422.04 :math:`6.53\,10^{-6}` 14
   RS2    512  675761094656 420.55 :math:`6.53\,10^{-6}` —
   RSB    512  664971247616 424.44 :math:`6.53\,10^{-6}` 10
   RG2    512  663561961472 411.79 :math:`4.62\,10^{-6}` 17
   Cyclic 256  553634758656 413.64 :math:`2.77\,10^{-5}` 15
   C2     256  553634758656 407.54 :math:`2.77\,10^{-5}` 20
   CB     256  545435942912 413.24 :math:`2.76\,10^{-5}` 18
   CF     256  544398901248 410.41 :math:`2.77\,10^{-5}` 15
   ====== ==== ============ ====== ===================== ===========

Times are separate medians of 24 products. We measured eight rounds per Gaussian input pair with seeds :math:`8192+t` for :math:`t=176821,516739,883211`. For each input every method occupied each position once and every ordered pair of distinct methods occurred adjacently once. Every warmup entry was checked against a panelled FP64 reference, with relative Frobenius error below :math:`2\cdot10^{-4}`. The table uses the largest of three errors. RS and RS2 agreed bit for bit, as did Cyclic and C2. The timed repetitions were not verified separately. Memory pressure was elevated at 40 of 82 driver samples for the first input and at none of the 62 and 63 for the other two.

For percentage savings we take the median of :math:`100(1-T/T_0)` within rounds. C2 saved :math:`18.07\%` of the operations, :math:`2.93\%` of GPU time and :math:`2.76\%` of submission-to-completion time against RS2, the standard Strassen control with the lowest separate median. Its GPU savings by input were :math:`4.95\%,3.24\%,0.96\%`. Against RG2 the corresponding savings were :math:`2.88\%,2.22\%,-0.60\%`. The combined scheduling and unroll change from Cyclic to C2 saved :math:`2.09\%` of paired GPU time without altering arithmetic.

CF saved :math:`19.44\%` of arithmetic and :math:`2.66\%` of GPU time against RS2. Comparing CF directly with C2, it saved :math:`1.67\%` of operations and took :math:`1.38\%` more GPU time. RSB took :math:`1.12\%` longer than RS2 in pairs. The basis change improved the arithmetic bound but did not deliver the fastest kernel. The different leaf lengths, three input pairs and single device limit extrapolation. The program and trial checks are in ``check_basis_program.py`` and ``check_basis_trials.py``.

Holding out an entire input pair
--------------------------------

Selecting the fastest programs on the same observations used to score them can change the comparison. We made a retrospective check in each experiment separately. Hold out all rounds on one Gaussian input pair. Within each family select the program with the smallest median GPU time pooled over the other two inputs. Use these choices on the omitted input for both clocks, rotating the omission three times. Pool the resulting paired fractional savings and take their median. Thus the choice changes only between input pairs.

For the fragment experiment choose between Late, Early and Both on the cyclic side and between three-level Strassen and RS on the other. For the basis experiment use Cyclic, C2, CB and CF against RS, RS2 and RSB. For the wider orders use W and WR against S3, S4, RS and R4. Direct MPS and the balanced rank-48 formula belong to neither family.

.. container:: center

   ========== ========= ================ ================ ======== ======
   Experiment :math:`n` GPU saved        Wall saved       GPU wins Rounds
   ========== ========= ================ ================ ======== ======
   Fragment   4096      :math:`-14.76\%` :math:`-14.29\%` 1        18
   Fragment   6144      :math:`-5.48\%`  :math:`-5.30\%`  0        18
   Fragment   8192      :math:`0.16\%`   :math:`0.13\%`   9        18
   Basis      8192      :math:`1.86\%`   :math:`1.69\%`   17       24
   Wide       9216      :math:`3.58\%`   :math:`3.09\%`   14       24
   Wide       10240     :math:`7.56\%`   :math:`7.35\%`   21       24
   ========== ========= ================ ================ ======== ======

For the basis experiment the three choices in seed order were C2 against RS, CB against RS2 and C2 against RS2. They saved :math:`3.15\%,0.83\%,0.96\%` of GPU time. The single pair C2 and RS2 gave a larger pooled saving of :math:`2.93\%`. At both wider orders all three omissions selected WR and RS. These data retain the memory pressure caveats of the original experiments. The training sets overlap and there are only three inputs per order and experiment. This checks sensitivity to selection among the recorded methods. It supplies no independent replication. The choices and timings can be regenerated with ``held_input.py``.

In a second check, let the reference also choose the balanced rank-48 variant and, where present, direct MPS. In a third check put the balanced variant among the *candidates* and use only standard Strassen as reference. The remaining protocol stays fixed.

.. container:: center

   ========== ========= ==================== ====================
   Experiment :math:`n` Cyclic vs all others Combined vs standard
   ========== ========= ==================== ====================
   Fragment   4096      :math:`-13.82\%`     :math:`2.10\%`
   Fragment   6144      :math:`-8.08\%`      :math:`1.48\%`
   Fragment   8192      :math:`-0.90\%`      :math:`5.19\%`
   Basis      8192      :math:`-0.37\%`      :math:`1.86\%`
   Wide       9216      :math:`1.96\%`       :math:`3.58\%`
   Wide       10240     :math:`4.85\%`       :math:`7.56\%`
   ========== ========= ==================== ====================

These are paired GPU savings. The combined choice always selects the balanced variant for the fragment experiment, even at 8192. It selects a cyclic variant in every basis and wide fold. The reversal between the two 8192 experiments shows that these data do not identify a unique transition order. Against the broader reference, the cyclic choice loses at 8192 in both experiments and wins at both larger orders.
