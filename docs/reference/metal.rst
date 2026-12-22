.. Generated from manuscript/balanced-products.tex by docs/generate.py

9. A Metal measurement of the six-torsor product
================================================

Use the side-eight circuit from the previous section. The exterior bit comes first in each matrix index, followed by the block bit, the two base-:math:`t` digits and the index within the leaf. The simultaneous choice of indexing on rows, inner indices and columns leaves the output in ordinary row-major order. The preliminary binary sums commute with the digit maps. The seven actual products still take place within each live grid point.

Streaming the product.
^^^^^^^^^^^^^^^^^^^^^^

Put :math:`m=t+2`, :math:`d=t+1`. Each axis stores the :math:`t` signed copies and one pivot, omitting the prescribed zero. One thread handles each four-component vector along a fibre. Group consecutive pairs of values of :math:`p_1` and keep a strip of values of :math:`p_0` in memory. A threadgroup fixes :math:`p_0,\ldots,p_3`. In round :math:`r` row :math:`p_4=x` visits column :math:`p_5=(x+r)\bmod m`. Each column then has exactly one writer, with a barrier between rounds. The weight sign is :math:`(-1)^{p_0+p_1+p_2+p_3+r}` since :math:`m` is even. A point survives precisely when each slot :math:`s` has at most one coordinate equal to :math:`s` among its two labels and at most one among the four others. Skip all multiplications at the remaining points.

For the binary output put :math:`H=p_1'-p_2'-p_5'` where :math:`p_i'` now denotes the :math:`i`\ th of the seven products. Return :math:`(H+p_7',H+p_6',p_2'+p_4',p_3'+p_5')` before weighting. Row and column sums accumulate in registers and threadgroup memory respectively. Finish the other omitted-coordinate sums and transpose the four axis transforms. A returned tuple :math:`(a,d',u,v)` gives :math:`(a+u,v,u,d'+v)` after the exterior transpose. The full array of point products would take :math:`18^6\cdot16^2\cdot4` bytes at 8192. The shared Metal buffers for all four methods take less than 2946 MiB there.

Extra additions.
^^^^^^^^^^^^^^^^

With :math:`b` strips and point side :math:`k`, the generated grid maps cost

.. math::

   k^2\left[4(3t-2)(d^4-t^4)+3(3+b)m^5+2R
               +2(m-1)m^5+8md^4\right].

The two forward axis transforms use :math:`t-1` additions per fibre and their test adjoint uses :math:`t`. Each four-leaf star costs three additions even with padded zeros. The star omitting :math:`p_0` is formed once per strip. Two input sums remain per live point. The last terms price two length-:math:`m` projections and eight second projections, each of the latter including its addition to the accumulator. At 8192, :math:`t=k=16` and :math:`b=3`. Adding the exterior, internal binary and leaf operations from the preceding section gives :math:`284\,939\,564\,096` operations, a saving of :math:`24.87\%` against :math:`379\,244\,081\,472`. This charges :math:`8\,209\,088\,000` extra operations over the pruned circuit. Address operations, memory traffic, barriers and shuffles are outside both scalar bills.

Matched and practical controls.
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Each SIMD group of 32 lanes evaluates an :math:`8\times8` product with two entries per lane. Each entry uses two four-term dot chains and a final addition. The full-depth Strassen implementation uses this identical routine. It streams the outer levels and fuses the last two levels, avoiding the storage of 49 intermediate products per group. The two additional controls are direct MPS and three Strassen levels with MPS leaves of order :math:`n/8`.

.. container:: center

   +-------+---------+------------------------+---------------------+--------+----------------------+----------------------+
   |       | Median GPU time (ms)                                            | Cycle saving vs. deep :math:`\mathsf S`     |
   +-------+---------+------------------------+---------------------+--------+----------------------+----------------------+
   | Order | Cycle   | Deep :math:`\mathsf S` | :math:`\mathsf S^3` | MPS    | Operations           | GPU time             |
   +-------+---------+------------------------+---------------------+--------+----------------------+----------------------+
   | 2048  | 55.25   | 59.14                  | 8.24                | 5.45   | 2.54%                | 6.20%                |
   +-------+---------+------------------------+---------------------+--------+----------------------+----------------------+
   | 4096  | 493.72  | 613.92                 | 69.53               | 73.55  | 23.66%               | 17.56%               |
   +-------+---------+------------------------+---------------------+--------+----------------------+----------------------+
   | 8192  | 2992.20 | 4163.12                | 497.28              | 816.12 | 24.87%               | 27.95%               |
   +-------+---------+------------------------+---------------------+--------+----------------------+----------------------+

At 2048 use :math:`t=8,k=16`, at 4096 use :math:`t=16,k=8`, both with :math:`b=1`. The latter uses a single classical product per point and omits the binary maps. Deep :math:`\mathsf S` stops at side eight throughout.

All four methods ran on the same Apple M5. Use resident real FP32 inputs, fast math and reduced precision disabled, and one serial queue with shared buffers per input pair. The Gaussian seeds were the order plus 138927, 381719 and 573047. Each method ran one warmup and four timed calls per input, once in each position with each ordered neighbor pair occurring once. GPU intervals span the first command buffer’s start to the last buffer’s end including gaps, transforms and output assembly. Generation, compilation, file I/O and comparison are outside the clocks. On each first warmup, compare every entry to a panelwise FP64 product as above. The largest relative Frobenius errors at 8192 in table order were :math:`2.1342\cdot10^{-5},6.8388\cdot10^{-5},4.5996\cdot10^{-6}` and :math:`1.6206\cdot10^{-6}`, rounded up. Ternary integer fixtures at 128, 256 and 512 gave exact equality for all four methods.

Time savings are medians of within-round fractional reductions. The cycle won 11, 12 and 12 of the twelve GPU comparisons with deep :math:`\mathsf S` in increasing size order. At 8192 the three input-wise median savings were 28.63%, 27.75% and 28.76%. The pooled median including submission and waiting was 27.88%. The cycle took 6.03 times as long as :math:`\mathsf S^3` and 3.76 times as long as direct MPS on paired GPU clocks at 8192. The repeated rounds describe this machine and these implementations. They do not establish a timing bound or isolate the cost of memory traffic.

The generator ``cycle_gpu.py`` and the record checker ``check_cycle_gpu.py`` use NumPy. The latter regenerates shader, schedule and operand hashes and checks the dispatch counts and paired statistics. Repeating the full products requires Metal.

Equal optimization of the side-eight leaf.
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A follow-up compared the two explicit-shuffle methods with two versions using the same FP32 ``simdgroup_multiply`` instruction. For a SIMD lane :math:`i=0,\ldots,31`, write :math:`i=(b_4 b_3 b_2 b_1 b_0)_2`. The measured index of the consecutive pair in a row-major tile is :math:`(b_4 b_2 b_1 b_3 b_0)_2`. A tagged tile checks the permutation at run time. Packing and reconstruction incorporate this permutation. Each method retains its own grid or recursion and the represented classical scalar count. The native reduction can round differently.

.. container:: center

   =================== ============== ============= =============
   At 8192             Shuffle GPU ms Native GPU ms Paired saving
   =================== ============== ============= =============
   Cycle               3106.14        1718.81       42.82%
   Ten standard levels 4369.01        2175.73       49.34%
   =================== ============== ============= =============

The cycle saved 27.78% with shuffles in these new rounds. With both leaves optimized it won all 12 pairs, saving 19.34% on the GPU and 19.66% including submission. The three input-wise GPU savings were 18.20%, 22.82% and 16.16%. The largest relative errors after optimization were below :math:`2.20\cdot10^{-5}` for the cycle and :math:`7.27\cdot10^{-5}` for ten standard levels. A separate diagnostic with extra command boundaries measured 1929 and 921 ms respectively for the original and optimized point-product and first projection stage of the cycle. We excluded this run from all paired results.
