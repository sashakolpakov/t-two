.. Generated from manuscript/balanced-products.tex by docs/generate.py

.. _direct:

17. Which sums should we keep?
==============================

At order 10240 the storage calculation in Section :ref:`14.5 <compact>` has a particularly simple interpretation. Each block holds :math:`512^2` single-precision numbers and occupies one MiB. The two inputs and the output take 1200 MiB. Keeping every shared sum brings the total to 2602 MiB. We wanted to run below 2048 MiB. What should we give up?

Two ways to cut the output
--------------------------

First split every block into four horizontal strips. The left operand and result shrink together. The right operand stays intact. This preserves the order of every inner product. It also means that we form the right operand of a batch four times. We keep its initial 487 shared blocks, placing 100 of them in the last quarter of the output until the final strip is ready to be written. The right suffix has 6738 scalar gates at each position, so the three extra evaluations cost :math:`3\cdot6738\cdot512^2` operations.

A second possibility is to walk around the four quadrants of each block, starting at the top left and moving clockwise. Across a horizontal move we keep the left input. Across a vertical move we keep the right input. Each of the two suffixes acts four times on half the positions, and the initial right map acts three times on half the positions. The extra work per position is therefore :math:`7237+6738+1618/2=14784` operations. Neither schedule changes the order in which contributions arrive at the result.

A single pass
-------------

The 487 intermediate blocks have very different uses. For every ordered pair of distinct ordinary labels, four of them depend on a small set of raw input blocks. This gives :math:`4\cdot10\cdot9=360` blocks on each side. An individual expression in this group reads at most seven raw blocks. Some of the other expressions read more than two hundred. We keep the other 127.

Here is the construction in terms of the linear programs of Section :ref:`14 <wide>`. In each input program mark the 360 ordinary off-diagonal outputs at the cut. Start at the unmarked outputs and follow dependencies back to the raw inputs. Evaluate the resulting subprogram once. Next, for each of the 29 batches, start at the marked outputs it uses, take the union of their ancestors and evaluate each gate of this union once in its original order. Feed those values and the required unmarked values into the original batch program. Traverse the batches in their original order and leave the transpose program unchanged.

Induction on the gate order gives the same operands at every use. The induction also works in floating point provided the same operations are rounded in the same way. We checked this at the level of generated source by assigning the same identifier to identical expressions. The initial identifiers encode the raw addresses. Each subsequent identifier records the operator, constants, signs and ordered arguments. Substituting the stored values at their uses gave identical identifiers for all :math:`2\cdot3990` packed expressions. The product and reconstruction kernels were unchanged.

The first 144 blocks of the output can now hold the result of any batch. Number the blocks from zero and store the two sets of 127 values in :math:`[144,271)` and :math:`[271,398)`. The last two blocks are unused until reconstruction. Each batch reads its inputs before writing its result. All 487 output accumulators are separate. After the last batch, the reconstruction can overwrite all 400 output blocks. Two workspaces of 144 blocks each for the leaf operands bring the total to

.. math:: 1200+487+2\cdot144=1975\ \mathrm{MiB}.

This is why the storage minimum in Section :ref:`14.5 <compact>` needed its hypothesis about recomputation.

The two new input programs use 22165 scalar gates per position in place of :math:`8809+8356`. We call the schedule with the twofold unroll request D2. Its bill is :math:`988736651264+5000\cdot512^2=990047371264`. The table counts reads and writes in the linear maps, including the read in an accumulation. These counts do not measure cache misses or physical transfers.

.. container:: center

   =========== ================ =========== =================
   Schedule    Extra operations Map words   GPU saving vs RS2
   =========== ================ =========== =================
   Four strips 5298978816       10908336128 :math:`-9.74\%`
   Quadrants   3875536896       9398255616  :math:`-5.07\%`
   Single pass 1310720000       6029312000  :math:`9.37\%`
   =========== ================ =========== =================

The three rows come from separate sessions. We paired each method with the Strassen calls in its own session. The comparison cannot tell us how many milliseconds a saved read was worth.

Playing the same inputs twice
-----------------------------

We used one Apple M5 and resident FP32 arrays. Each command included packing, products and reconstruction. GPU time ran from the start to the end timestamp of the command buffer. The wall clock started at command buffer creation and stopped on completion. Compilation, host transfers and the accuracy check were outside both clocks. Fast math and reduced precision were disabled. The GPU used 256 threads per threadgroup and the same :math:`32\times32` microtile on both sides.

For each seed, generate :math:`A` then :math:`B` in successive panels of 128 rows using NumPy’s default generator and single-precision standard normal samples. The first three seeds were 187061, 526979 and 893451. In each four-method experiment warm up every method once, then use two balanced cycles of four rounds. Each method occurs twice in each position and each ordered pair occurs twice as immediate neighbors. For a candidate time :math:`x` and reference time :math:`y` in one round, take :math:`1-x/y` and report its median over rounds. Time columns below are separate medians. All three input pairs have equal weight.

RS2 packs the full right operand of each outer group and processes the left operand and output in strips of 320 rows out of 1280. RG2 uses the balanced order-four digit and RSQ uses the register square. The first comparison kept these three controls.

.. container:: center

   ====== ======= ======= =============== =======
   Method GPU ms  Wall ms D2 GPU saving   D2 wins
   ====== ======= ======= =============== =======
   D2     942.66  955.72  —               —
   RS2    1027.14 1041.94 :math:`9.37\%`  23/24
   RG2    1007.72 1022.01 :math:`7.35\%`  22/24
   RSQ    1076.72 1086.78 :math:`12.21\%` 23/24
   ====== ======= ======= =============== =======

Against RS2 the saving was :math:`8.40\%` on the wall clock and :math:`24.93\%` in arithmetic. At order 1280, on one pair drawn uniformly from :math:`\{-1,0,1\}` with seed 178101, RS2 won all eight GPU rounds. The extra work in the linear maps matters more at small orders.

For the second comparison we doubled the Strassen strip width to 640 rows. Denote these programs by HS2 and HS4 and the direct programs by D2 and D4, where the suffix gives the requested unroll factor. The common allocation was 1993.25 MiB. For each input pair choose the fastest member of each family by median GPU time on the other two pairs. Break ties by name. Every choice was D2 against HS2. The paired GPU savings on the omitted pairs were :math:`8.57\%`, :math:`7.45\%` and :math:`9.43\%`. Pooled over 24 rounds the saving was :math:`8.81\%` on the GPU and :math:`7.50\%` on the wall clock, with 23 wins on each clock. The training sets overlap. Memory pressure rose during the first trial of this session.

Would we make the same choice on fresh inputs?
----------------------------------------------

By this point we had looked at the same three pairs often enough to know which programs tended to win. We fixed D2 and HS2, kept their Metal source unchanged, and drew three new pairs. The test used Python 3.14.6 and NumPy 2.4.4 on macOS 26.4.1. Each experiment used the same 1993.25 MiB pool as the preceding one. After one warmup per method, we ran four pairs of rounds. Within a pair the two methods exchanged places. Each method therefore ran first four times and second four times.

.. container:: center

   ======== ====== ======= =============== =============== ========
   Seed     D2 ms  HS2 ms  GPU saved       Wall saved      GPU wins
   ======== ====== ======= =============== =============== ========
   20261222 926.31 1057.04 :math:`9.74\%`  :math:`9.72\%`  8/8
   20261223 981.32 1082.55 :math:`10.32\%` :math:`10.12\%` 7/8
   20261224 953.33 1092.10 :math:`11.70\%` :math:`11.99\%` 8/8
   Pooled   962.51 1079.12 :math:`10.83\%` :math:`10.59\%` 23/24
   ======== ====== ======= =============== =============== ========

The millisecond columns give GPU medians. On the wall clock the pooled medians were 964.67 and 1083.02 ms, again with 23 wins for D2. We retained all rounds. Memory pressure rose during the first and third trials. The machine also ran other work, including CPU checks. We did not control clock frequencies. The 24 rounds measure repeated calls on three inputs, not 24 independent draws. The change in absolute times between sessions is one reason to compare calls within a round.

After timing, we replayed each method and checked that its output agreed byte for byte with its warmup. For every panel of 256 rows and 512 columns we computed the reference product in FP64 using the original FP32 entries. We accumulated the squared errors over all :math:`104857600` entries and divided their square root by the Frobenius norm of the reference. The acceptance threshold was :math:`2\cdot10^{-4}`. The largest relative errors were :math:`3.53\cdot10^{-5}` for D2 and :math:`7.29\cdot10^{-6}` for HS2. Both passed, but the factor of almost five between them matters if accuracy is the limiting resource. The test does not bound the error for arbitrary input matrices.
