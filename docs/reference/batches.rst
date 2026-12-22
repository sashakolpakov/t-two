.. Generated from manuscript/balanced-products.tex by docs/generate.py

.. _wide:

14. Translating larger batches and charging each register panel
===============================================================

The preceding experiments suggest increasing the outside order while holding the register leaf at side 256. This lets a larger proportion of the work go into algebraic compression without introducing another level of binary recursion. We give the schedules used for two such products, a finite check using their label symmetries, and a separate arithmetic comparison for all sufficiently large orders.

Two cyclic schedules
--------------------

At even order :math:`b=2d` use the same signed lift with free origin zero and with :math:`d` in place of 8. The common lower shear uses :math:`J_d/(2(d-2))`. There are

.. math::

   R_b=16\binom{d+1}{3}+24\binom d2+26d+10
        =\frac{b^3+9b^2+17b+12}{3}+6

terms. Each ordinary label lies on the torsor :math:`\mathbb Z/d`. The closing label :math:`d` stays fixed. Write :math:`T(v)` for the set of all triples from a digit string :math:`v`, :math:`E(v)` for all pairs. In the next table, translate *all* the labels in one row by the same :math:`j` for :math:`0\le j<p`. An entry in the closing column denotes a pair with the extra vertex :math:`d` attached. A path entry contains both directions. The last two columns give the number of products and the width at the cut for one batch.

.. container:: center

   +-----------+-----------+--------------------------------------+----------------+----------------+------+-------+
   | :math:`d` | :math:`p` | Ordinary triples                     | Closing        | Paths          | Size | Width |
   +===========+===========+======================================+================+================+======+=======+
   | 9         | 9         | :math:`T(01235)\setminus\{012,013\}` | —              | —              | 128  | 80    |
   +-----------+-----------+--------------------------------------+----------------+----------------+------+-------+
   | 9         | 9         | 016                                  | 01,02,16       | 01,02,16       | 136  | 80    |
   +-----------+-----------+--------------------------------------+----------------+----------------+------+-------+
   | 9         | 3         | 036                                  | :math:`E(036)` | :math:`E(036)` | 136  | 60    |
   +-----------+-----------+--------------------------------------+----------------+----------------+------+-------+
   | 10        | 10        | :math:`T(01236)\setminus\{012\}`     | —              | —              | 144  | 80    |
   +-----------+-----------+--------------------------------------+----------------+----------------+------+-------+
   | 10        | 10        | 017                                  | :math:`E(017)` | :math:`E(017)` | 136  | 60    |
   +-----------+-----------+--------------------------------------+----------------+----------------+------+-------+
   | 10        | 5         | 027,257,024,579                      | 02,57,27       | 27             | 136  | 110   |
   +-----------+-----------+--------------------------------------+----------------+----------------+------+-------+
   | 10        | 2         | —                                    | —              | 02,24,46,68,08 | 120  | 65    |
   +-----------+-----------+--------------------------------------+----------------+----------------+------+-------+

To check coverage, sort the digits after each shift. In each column the resulting list has no duplicates and length respectively :math:`\binom d3,\binom d2,\binom d2`. The short periods are essential. For example, with ten labels the half-turn exchanges the two triples 027 and 257, exchanges 024 and 579, and fixes the diameter 27. The five distance-two paths on the even labels have just two translates. With nine labels the cosets of :math:`\{0,3,6\}` give exactly three equilateral triangles. The widths follow from the same :math:`8,7,5` incidence rule as at order 16. The program ``larger_groups.py`` checks these finite lists, their periods and the actual wire dependencies in each of the three slots.

Cutting after the margins gives :math:`4d(d-1)+12d+7` live values. Split off a batch of :math:`26\lceil d/2\rceil` boundary products and put the rest with the ten center terms. For :math:`d=9` the final widths are 67 and 55, and for :math:`d=10` both are 67. The forward bills, including all repeats at the boundary, are :math:`(6743,6370,6370)` and :math:`(8809,8356,8356)`. Adding :math:`R_b-b^2` for transposition gives :math:`L_{18}=22187` and :math:`L_{20}=29111` outer operations per position. Every map uses the same batch order. We keep the input permutation at the shared prefix in the register implementation.

Checking a tensor by relabeling
-------------------------------

An exhaustive check of tensor coefficients quickly becomes expensive. Here it suffices to check the actions of two generators on every *linear* map and then only eight first-slot coordinate slices. Use the long cycle and the transposition of labels 0 and 1. They generate the full symmetric group since conjugation gives all adjacent transpositions. Apply a permutation simultaneously in both halves of the row and column labels in each trace slot.

Match each term to its relabeled term. For a cyclic triangle sum record the three vertices up to cyclic rotation. For an open triangle record the ordered triple. Keep the block choice in both cases. For a path keep the ordered edge and the term index from 0 to 11. For a boundary term keep its label and index from 0 to 25. Fix the ten center indices. For each generator check that this correspondence is a permutation and that, for each of the three programs :math:`f`, every row satisfies the identity

.. math:: f_j((x_{\pi(i)})_i)=f_{\pi_*(j)}(x).

Here :math:`\pi` acts on input coordinates and :math:`\pi_*` on the terms. The same :math:`\pi_*` in the three slots proves invariance of the trilinear sum. The exact trace is invariant by simultaneous conjugation. First-slot matrix units have eight orbits, according to the two half indices and whether the two ordinary labels agree. Thus for each pair of half indices it suffices to use ordinary index pairs :math:`(0,0)` and :math:`(0,1)`.

For reproducibility, clear denominators gate by gate as in Section :ref:`13 <planes>`. Bring each program’s output rows to a common denominator. If :math:`B` bounds their scaled row one-norms, check the action identities by packing up to 48 input units per integer in radix :math:`2^s>2B`. A zero difference forces every digit to vanish by successive reduction and division. Use the same chunking for the second slot of the trace check, with its own triple-product bound. The independent order-18 and order-20 checks also ran every first matrix unit. The wider proofs use the eight representatives. The verification code is ``lift_orbits.py``.

What can be guaranteed with large classical stops?
--------------------------------------------------

The following comparison isolates the effect of limiting the last bilinear split. It is useful to distinguish the contracted length of a classical product from the size of an instruction that accumulates a piece of a dot product. The limit is on the former.

.. container:: lemma
   :name: largefloor

   **Lemma 15**. Let :math:`m\ge4` and :math:`\lambda=7/4`. Consider any finite tree of the rectangular real splits, tilings and padding of Theorem :ref:`3 <depth>`. Grant all internal operations for free. A stop on :math:`(x,y,z)` requires only :math:`y\ge m` and costs at least :math:`xz(2y-1)`. Its output dimensions are unrestricted. Every tree costs at least

   .. math::

      xz F_m(y),\qquad
       F_m(y)=\min_{j\ge0}\lambda^j\max\{2m-1,\,2y/2^j-1\}.

.. container:: proof

   *Proof.* Write :math:`F=F_m` and :math:`C=2m-1`. The function is nondecreasing, :math:`F(y)\le\lambda F(y/2)` by shifting the minimizing index, and the stopping bound follows at :math:`j=0`. We prove subadditivity :math:`F(a+b)\le F(a)+F(b)`. For :math:`a+b<m` this is immediate. Otherwise choose :math:`j` with :math:`m\le(a+b)/2^j<2m` and set :math:`A=a/2^j,\ B=b/2^j`. For either :math:`X=A,B`,

   .. math::

      \lambda^{-j}F(2^j X)
       \ge\min\{\max(C,2X-1),\lambda C,2X\}.

   Indeed, the first two terms cover indices :math:`j` and above. For :math:`i<j` use :math:`\max(C,2s-1)\ge(2-1/m)s` and :math:`(2-1/m)(8/7)^{j-i}\ge2`. The target after dividing by :math:`\lambda^j` is at most :math:`\min\{2(A+B)-1,\lambda C\}` by testing :math:`j,j+1`. If :math:`A,B\ge C/2`, the two lower bounds sum to at least :math:`2C`. Otherwise the smaller :math:`X` contributes at least :math:`2X` and the other :math:`Y` at least :math:`\min(2Y-1,\lambda C)`. Both cases give the assertion.

   Induct on the tree. Monotonicity handles padding and the shifted inequality handles seven half-size children, including rounding. For a box tiling fix each output coordinate. The boxes through it partition its contracted index set, so subadditivity pays for that coordinate. Sum over all output coordinates. ◻

For :math:`y\ge m`, :math:`F_m(2y)=\lambda F_m(y)` since the term at depth zero cannot improve the shifted minimum. At :math:`m=256` and the two timed orders, five uniform levels attain the lower bound with free maps. The corresponding terminal widths are 288 and 320.

.. container:: theorem
   :name: retainedwide

   **Theorem 16**. At every integer order at least 9216, a lifted real product uses at least :math:`5.05\%` fewer operations than every tree of Lemma :ref:`15 <largefloor>` with :math:`m=256`. From 10240 onward the guarantee is :math:`8.13\%`. These prices include repeated linear forms in 16-wide panels. Materializing the forms once and omitting the initial additions into zero gives :math:`9.22\%` and :math:`12.15\%`, respectively, in the classical arithmetic model. Both constructions have final contracted lengths at least 256.

.. container:: proof

   *Proof.* For :math:`9216\le n<10240` put :math:`q=n`, :math:`r=0`. For larger :math:`n` take :math:`q=n/2^r\in[10240,20480)`. Choose :math:`b` by the table below. Let :math:`k=\max(512,2\lceil q/(2b)\rceil)` and :math:`h=k/2`. Pad to :math:`2^rbk` and apply :math:`r` ordinary seven-product levels. At order :math:`bk` use the order-:math:`b` lift, then a final seven-product split in each of its :math:`R_b` children of side :math:`k`. The panel price at :math:`bk` is

   .. math:: U_b(k)=L_b k^2+R_b h^2\big(14h+10\lceil h/16\rceil+8\big).

   Divide each output index of length :math:`h` into panels of at most 16. Recompute five left forms for each column panel and five right forms for each row panel. Charge eight sums per output position and two operations for each multiply-accumulate, including the first addition to zero. Partial panels compute their useful entries only. This is an arithmetic construction. Device code for the two timed orders uses complete panels. For shared forms replace the parenthesis by :math:`7(2h-1)+18`.

   The :math:`r` exterior levels cost :math:`6(7^r-4^r)(bk)^2` in addition to :math:`7^r U_b(k)`. Divide the total and the lower bound by :math:`7^r`. The denominator becomes :math:`q^2F_{256}(q)`. For the numerator set :math:`K=q/b+2`. In every indicated range :math:`K\ge512` and :math:`k\le K`. Using :math:`\lceil k/32\rceil\le k/32+15/16` for even :math:`k`, an upper bound is

   .. math::

      K^2\left(L_b+R_b\,g(K)+6b^2{\bf1}_{b\ne18}\right),
       \quad
       g(K)=\begin{cases}
       117K/64+139/32 &\text{panels},\\
       7K/4+11/4 &\text{shared}.
       \end{cases}

   The indicator exploits :math:`r=0` throughout the first interval. The orders 28 and 30 use the full forward programs without batching. The transpose adds :math:`R_b-b^2` as before.

   On the indicated range,

   .. math::

      F_{256}(q)=\begin{cases}
       \lambda^5(q/16-1) & 9216\le q\le14324,\\
       \lambda^6\cdot511 & 14324\le q\le16384,\\
       \lambda^6(q/32-1)&16384\le q\le20480.
       \end{cases}

   Indeed the unsaturated expressions decrease with depth and the saturated ones increase. On either sloping segment the numerator divided by :math:`q^3` decreases, while :math:`F_{256}(q)/q` increases. On the constant segment the bound on the ratio is convex, being a nonnegative combination of :math:`q,1,1/q,1/q^2`. The table therefore checks all orders by substitution at the listed endpoints. At a switch we include both endpoint evaluations.

   .. container:: center

      +-----------+-------------------------+-------------+-------------+--------------+---------------+
      | :math:`b` | Endpoints for :math:`q` | :math:`R_b` | :math:`L_b` | Panel saving | Shared saving |
      +===========+=========================+=============+=============+==============+===============+
      | 18        | 9216, 10240             | 3028        | 22187       | 5.05%        | 9.22%         |
      +-----------+-------------------------+-------------+-------------+--------------+---------------+
      | 20        | 10240, 14324            | 3990        | 29111       | 8.75%        | 12.75%        |
      +-----------+-------------------------+-------------+-------------+--------------+---------------+
      | 28        | 14324, 15360            | 9838        | 70965       | 12.28%       | 16.12%        |
      +-----------+-------------------------+-------------+-------------+--------------+---------------+
      | 30        | 15360, 16384, 20480     | 11880       | 85539       | 8.13%        | 12.15%        |
      +-----------+-------------------------+-------------+-------------+--------------+---------------+

   Here savings are rounded down. ``retained_wide.py`` evaluates the bounds using rational arithmetic and checks each lifted identity. For :math:`b=18,20`, ``check_wide_trials.py`` independently checks the batched gate counts against the generated programs. ◻

Sharing the forms while keeping all additions into zero gives :math:`14h+18` in the parenthesis of :math:`U_b`, hence :math:`g(K)=7K/4+18/4`. The same endpoints give guarantees of :math:`9.04\%` and :math:`11.99\%`. Using classical dot products saves a further :math:`7R_bh^2` operations per call at order :math:`bk`. These bills include arithmetic on padded entries. They exclude data movement for padding, layout changes, and storing and rereading shared forms.

The condition on the length of the final classical products matters. At 9216 the panel calculation costs :math:`750374354944` against a lower bound of :math:`801572889600`. At 10240 the corresponding counts are :math:`988736651264` and :math:`1099742515200`. Allow six standard splits ending at 144 and 160, respectively, and their complete prices including all standard additions fall to :math:`714284303616` and :math:`978210534400`. Both beat the panel count. The deeper six-torsor arithmetic theorem has a different construction and comparison class. No time bound follows from Theorem :ref:`16 <retainedwide>`.

Matched GPU tests beyond 8192
-----------------------------

We tested the two wider constructions at their natural orders :math:`18\cdot512` and :math:`20\cdot512`. Denote the cyclic schedule with MPS leaves by :math:`W` and the same schedule with the last register split by :math:`W_R`. We added a fifth-level standard control :math:`R_4`. It streams seven outer standard products, each evaluated as :math:`R_S` at half order. Thus :math:`R_4` receives the same register optimization. Its arithmetic is seven half-order :math:`R_S` bills plus :math:`18(n/2)^2`. We used two adjacent horizontal groups in its 9216 leaf traversal and four at 10240, so every cluster is complete. The microtile is 32 by 32 for all register methods. All comparators use the same input pair, GPU queue and FP32 precision. The actual last product sizes differ because the decompositions differ. Of the schedules in Theorem :ref:`16 <retainedwide>`, only the repeated panel versions :math:`W_R` at these two orders were timed. Both clocks include device packing and reconstruction with resident inputs. Host transfers and validation take place outside both clocks.

.. container:: center

   =================== ==== ====== ===== =======
   \                   9216        10240
   ------------------- ----------- -------------
   Method              Leaf GPU ms Leaf  GPU ms
   Direct MPS          9216 972.45 10240 1460.84
   :math:`\mathsf S^3` 1152 627.80 1280  850.11
   :math:`\mathsf S^4` 576  671.61 640   888.18
   :math:`R_S`         576  597.28 640   814.08
   :math:`R_4`         288  631.54 320   844.54
   :math:`R_G`         576  593.13 640   776.25
   :math:`W`           512  594.63 512   784.39
   :math:`W_R`         256  576.56 256   747.30
   =================== ==== ====== ===== =======

These are separate medians over 24 complete products per method per order. The following savings compare :math:`W_R` with the indicated reference, using exact gate counts and the median of :math:`1-T(W_R)/T` across the 24 pairs in the same rounds.

.. container:: center

   ========= =========== ========= ========= ========== ========
   :math:`n` Reference   Ops saved GPU saved Wall saved GPU wins
   ========= =========== ========= ========= ========== ========
   9216      :math:`R_S` 21.98%    3.58%     3.09%      14/24
             :math:`R_4` 11.16%    11.62%    11.48%     20/24
             :math:`R_G` 20.52%    2.64%     2.39%      15/24
             :math:`W`   8.25%     3.38%     3.40%      16/24
   10240     :math:`R_S` 25.03%    7.56%     7.35%      21/24
             :math:`R_4` 14.61%    11.63%    11.66%     23/24
             :math:`R_G` 23.62%    4.85%     4.67%      17/24
             :math:`W`   8.25%     5.19%     5.48%      19/24
   ========= =========== ========= ========= ========== ========

:math:`R_S` had the shortest median GPU time among the standard Strassen implementations. The three input-wise median GPU savings over :math:`R_S` were :math:`7.85\%,0.24\%,5.40\%` at 9216 and :math:`8.68\%,7.56\%,6.44\%` at 10240. :math:`R_G` is the faster balanced alternative to those controls in this experiment. The :math:`W_R` comparison with :math:`R_G` at 9216 reversed on one input. We have no general speedup theorem.

Use the protocol in Section :ref:`12 <registers>` with one warmup and eight balanced rounds for each of three independent input seeds, :math:`n` plus :math:`193813,483953,748651`. For a separate ternary test use 512 for all binary controls and 1152 and 1280 for the lifts with 64-side base products. The binary controls were exact on their test. The non-dyadic lifts were checked with the same relative tolerance of :math:`2\cdot10^{-4}` as for the Gaussian inputs. All warmup entries were checked against FP64. The maximum relative Frobenius errors at 9216 and 10240 were :math:`3.099\cdot10^{-5}` and :math:`3.528\cdot10^{-5}` for :math:`W_R` and :math:`6.922\cdot10^{-6}` and :math:`7.286\cdot10^{-6}` for :math:`R_S`.

The shared GPU pool, including input and output, was 2453 MiB at 9216 and 2949 MiB at 10240. The 10240 runs entered elevated macOS memory pressure during timing. We retained all rounds. The pressure check delays reference validation until pressure returns to normal. The machine was under ordinary varying load and no other GPU benchmark ran concurrently. The timings describe these sessions on one Apple M5. Run ``check_wide_trials.py`` to check source and plan commitments, the control and lift counts, input digests and the paired summaries.

.. _compact:

Reusing storage without changing the products
---------------------------------------------

A cut wire holds a :math:`k` by :math:`k` block. Keep the inputs read-only, reserve :math:`p` slots each for the two leaf operands and their result, and execute whole batches in sequence. A permutation of batches must preserve the summand order on every output wire. Here :math:`p` is the maximum batch size. The first :math:`p` slots of the final output hold the leaf result. The remaining :math:`4d^2-p` are available until the final scatter. Both prefixes are formed once before the first batch. An input wire lives until its last use. Each output wire lives from its first contribution until the final scatter. We allow neither recomputation nor encoding several live blocks in one slot.

.. container:: lemma

   **Lemma 17**. For these lifetimes and dedicated leaf buffers the minimum total allocation, including original inputs and final output, is 2150 slots for :math:`d=9` and 2602 slots for :math:`d=10`.

.. container:: proof

   *Proof.* Let :math:`v` be the cut width in one slot of the tensor, :math:`c_j` the number of distinct output wires touched through batch :math:`j`, and :math:`e_j` the combined number of input wires whose last use is at or before :math:`j`. Each batch reads its inputs before updating the output. An input may therefore retire in the same batch that first writes a new output wire. The peak cut occupancy is

   .. math:: 2v+E,\qquad E=\max\{0,\max_j(c_j-e_j)\}.

   The finite lists of Section :ref:`14 <wide>` give the following values, numbering batches from zero.

   .. container:: center

      +-----------+-----------+-----------+-----------+----------------------+----------+-------+
      | :math:`d` | :math:`v` | :math:`p` | :math:`E` | Maximizing :math:`j` | Peak cut | Total |
      +===========+===========+===========+===========+======================+==========+=======+
      | 9         | 403       | 136       | 288       | 6–9                  | 1094     | 2150  |
      +-----------+-----------+-----------+-----------+----------------------+----------+-------+
      | 10        | 487       | 144       | 396       | 12                   | 1370     | 2602  |
      +-----------+-----------+-----------+-----------+----------------------+----------+-------+

   To check that reordering cannot lower this peak, let :math:`S_i` be the output wires of batch :math:`i`. Draw :math:`i\to j` when :math:`i<j` and :math:`S_i\cap S_j\ne\emptyset`. A valid order must respect all arrows. Delete the unique vertex with no incoming arrows as long as it is unique. Applying this test to the listed batches forces the first 18 batches at :math:`d=9` and the first 20 at :math:`d=10`, in the displayed order. Both first peaks are in these forced prefixes. The address checker repeats the test using the emitted writes.

   Adding :math:`8d^2` slots for the two inputs and :math:`3p` dedicated leaf slots gives the lower bound. The output tail counts toward the cut storage.

   For attainment let :math:`t=(4d^2-p)/2`. From each input put the :math:`t` wires with latest last use in the output tail. This leaves :math:`v-t` slots in each of two separate arrays. Assign the first :math:`E` output wires in order of first contribution to a third array. Assign the rest in that order to slots in the separate input arrays in order of retirement. For every :math:`j` the number of such assignments required is at most :math:`\max(0,c_j-E)\le e_j`. If an input side has already retired any tail wires, all :math:`v-t` of its separate slots are available for reuse, and :math:`v-t\ge v-E`. Thus excluding the tail from reuse never prevents an assignment. All accumulated output wires stay outside the final destination, so its scatter can use a different lane permutation safely. ◻

The construction changes only the buffer bindings and offsets. The sorted scratch capacities are :math:`(309,309,288,136,136)` and :math:`(396,359,359,144,144)` slots. Both leaf variants use these pools, and all six controls fit them. At :math:`k=512` a slot holds one MiB of FP32 data. The savings are 303 and 347 MiB, respectively. They concern the shared data buffers. Neither compiler memory nor physical memory traffic is measured by this count. ``check_compact_wide.py`` reconstructs the lifetimes from the emitted addresses, checks every read and accumulation, and compares each arithmetic statement and leaf with its original.

For a separate replay we used the first archived input at each size and preserved the device, driver, method order and precision. The two ternary fixtures each matched four original warmup digests. The two full products each matched eight. Every warmup passed the FP64 check. Here are the GPU medians in ms and savings paired against :math:`R_S` over eight rounds on this one input per order.

.. container:: center

   ========= =========== =========== ========= ========== ========
   :math:`n` :math:`W_R` :math:`R_S` GPU saved Wall saved GPU wins
   ========= =========== =========== ========= ========== ========
   9216      570.68      609.73      7.57%     7.55%      6/8
   10240     722.61      803.74      7.36%     7.14%      7/8
   ========= =========== =========== ========= ========== ========

The replay required at least :math:`50\%` reported free memory before preparation and before timing. One attempt at 10240 stopped before timing at the second check. The completed runs at 9216 and 10240 had 121 and 164 pressure samples respectively during the driver, all normal. The largest sampling interval was below 0.52 seconds. These observations supplement the three-input results. Comparisons across sessions do not isolate a speed effect of buffer reuse. Run ``check_compact_trials.py`` to check the plans, warmup digests, memory samples and paired data.
