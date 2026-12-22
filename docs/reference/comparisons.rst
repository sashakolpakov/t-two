.. Generated from manuscript/balanced-products.tex by docs/generate.py

18. What does a practical advantage mean?
=========================================

A reader choosing a matrix multiply has a fair objection. If a library already does the job well, why compare with Strassen at all? The two comparisons answer different questions. A library call tells us what a user could get with almost no effort. Strassen tells us how far we could get by spending the same engineering effort on a familiar seven-product formula.

The shape of the product.
^^^^^^^^^^^^^^^^^^^^^^^^^

Benson and Ballard :ref:`[1] <bib-bb>` generated parallel programs for a range of small bilinear formulas. In their experiments Strassen was usually the strongest choice for square products. Other formulas overtook it on some rectangular shapes. For example, on products of shape :math:`N\times1600` by :math:`1600\times N` their :math:`4\times2` by :math:`2\times4` scheme improved performance by about :math:`5\%` over Strassen and :math:`10\%` over MKL in their sequential study. This makes geometric sense. When an index is short, dividing all three indices by two at each step can leave a particularly awkward inner product. A rectangular formula can spend its splits elsewhere. A win on that workload is useful in its own right. Here we ask about dense squares.

The quality of the control.
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Huang, Smith, Henry and van de Geijn :ref:`[2] <bib-blis>` showed how to use the packing buffers already present in BLIS to implement Strassen. A sum such as :math:`A_{11}+A_{22}` can be written straight into the format the multiplication kernel wants. Writing the sum to a temporary matrix and then reading it back to pack it would make the very same seven-product identity look worse. For this reason we give the Strassen program a choice of strip width and loop settings, and count the work of packing on both sides.

The machine and compiler.
^^^^^^^^^^^^^^^^^^^^^^^^^

Fawzi et al. :ref:`[3] <bib-at>` timed AlphaTensor decompositions on a V100 GPU and a TPU v2. Their hardware search targeted order 8192. Figure 5 puts the standard multiplication on each device at the baseline. Their optimized formulas also ran faster than two levels of Strassen in that comparison. The authors trace some of the gain to operations that XLA could fuse. This is particularly relevant here. A denser formula can run faster if its extra additions happen while the operands are already in registers. Conversely, saving a multiplication can be a poor bargain if it forces a round trip through a large array.

These experiments rule out an easy historical claim. Practical alternatives to Strassen have been demonstrated. Their results depend on the shape, precision, software and hardware. A percentage measured against cuBLAS on a V100 cannot be ranked against a percentage measured against a two-strip Strassen program on an M5. What we can do is change one choice at a time on the same machine.

Three comparisons on one device
-------------------------------

Consider three decisions a programmer could make with these results. The first is to replace an existing deep recursion while preserving the innermost kernel. At order 8192 the six-torsor program saves :math:`27.95\%` of paired time against that recursion. Yet a programmer free to stop earlier has an easier improvement. Three levels of Strassen followed by MPS take 497.28 ms, against 2992.20 ms for the cycle. This comparison isolates a real gain at fixed leaf size and shows exactly why that gain alone would be a poor deployment criterion.

The second decision is whether to use the cyclic lift when there is room for all its shared values. With the original register schedule at 10240, the GPU medians in the wider experiment were 747.30 ms for the lift, 814.08 ms for register Strassen, 850.11 ms for three levels with MPS leaves and 1460.84 ms for direct MPS. The paired saving against register Strassen was :math:`7.56\%`. A balanced order-four alternative took 776.25 ms. That last control matters because a comparison restricted to binary trees might overstate the appeal of the cyclic schedule. Memory pressure rose in all three large trials.

Finally suppose the shared pool must fit below two GiB. Now we must choose which intermediates to keep. In Section :ref:`17 <direct>` the one-pass schedule and two-strip Strassen both satisfy the limit. On fresh inputs the paired saving is :math:`10.83\%`. Subtracting 7.56 from 10.83 would tell us little about the value of recomputation. The control, the pool and the timing session all changed. In particular the smaller-pool experiment offers no fresh head-to-head measurement against direct MPS.

Accuracy is part of the choice.
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose an application budgets relative Frobenius error of :math:`10^{-5}` on the confirmation inputs. The largest observed two-strip Strassen error fits. The largest cyclic error does not. At the stated experimental cutoff of :math:`2\cdot10^{-4}` both pass. Selecting the faster implementation without first stating the accuracy budget could therefore change the answer. The example concerns only these inputs. A bound for a workload with cancellation would require a separate analysis.

What would transfer?
^^^^^^^^^^^^^^^^^^^^

The decomposition and the proof that a batch can rebuild a particular sum transfer unchanged to another machine. The preferred strip width, batch size and stopping depth may all change. A replication should first tune these choices for each competitor, freeze the programs, then run alternating orders on new inputs. A comparison with a library should use the same resident arrays, permitted precision and timing boundaries. This is also how one could test whether the gain survives on a second device.
