.. Generated from manuscript/balanced-products.tex by docs/generate.py

.. _sixcase:

7. A uniform real saving from six cyclic torsors
================================================

.. container:: theorem
   :name: cycles

   **Theorem 6**. At every integer :math:`n\ge8192`, one circuit for arbitrary dense real matrices uses at least 24.17% fewer unit-cost operations than every standard Strassen tree of Theorem :ref:`3 <depth>`. Against the 15- and 12-addition charges the corresponding guarantees are 20.41% and 16.27%. This construction requires no selected-pairs price table.

The core identity.
^^^^^^^^^^^^^^^^^^

Fix a digit length :math:`t\ge2` and set :math:`q=2t^2`. Use the pairing :math:`\sum A_{ih}B_{hj}Z_{ij}`, so the third slot here is the transpose of the trace test. Each index consists of a block bit and two ordered digits in :math:`[t]`. The three block bits are :math:`c=(j_0,i_0,h_0)`. Slot :math:`s=0,1,2` ignores bit :math:`s`. Make six labels :math:`(g,b)`, with :math:`g` modulo three and :math:`b` a bit. At each label take a cyclic torsor of :math:`t+2` points, numbered :math:`0,\ldots,t+1` from a chosen origin. Use common weights :math:`\omega_y=(-1)^y` for even :math:`t`, and :math:`\omega=(-(t+1),1,\ldots,1)` for odd :math:`t`. They sum to zero.

For a block triple :math:`c` put :math:`\epsilon=(-1)^{\sum c_i}` and :math:`x_s=\bigoplus_{i\ne s}c_i`. Form the ordered omission pair

.. math:: O_s(c)=((s,x_s),(s+\epsilon,1-x_{s+\epsilon})),

reversing the displayed order when :math:`\epsilon=-1`. Slot :math:`s` omits its own pair, using constant one there. The four active labels for the two ordered digit pairs are :math:`(O_1,O_2)` in :math:`A`, :math:`(O_2,O_0)` in :math:`B` and :math:`(O_1,O_0)` in :math:`Z`. For a label with active slots :math:`r<h` list the points outside :math:`\{r,h\}` in increasing order as :math:`v_i`. In these slots use respectively the columns

.. math::

   e_{v_i}-(\omega_{v_i}/\omega_h)e_h,\qquad
    e_{v_i}/\omega_{v_i}-e_r/\omega_r .

Each has weighted mean zero. Their weighted pairing at digits :math:`i,j` is :math:`\delta_{ij}`. In each slot transform the indicated block along its four active labels and sum its eight contributions over :math:`c`. For negative orientation give the two input contributions sign :math:`(-1)^{x_1}` and the test sign :math:`+1`. All positive signs are :math:`+1`. Multiply the three sums at each point of the sixfold product and sum with product weights.

To check this construction, expand over :math:`8^3` choices of one code per slot. Any label omitted at least twice gives zero by the mean or the total weight. Thus only triples partitioning the six labels by their omissions can survive. The eight equal-code triples give the required contractions by the pairings. Here is a finite verification of the other terms, also implemented in ``cycle_bound.py``. For each surviving triple :math:`(c_0,c_1,c_2)` renumber labels by their positions in the concatenation :math:`O_0(c_0),O_1(c_1),O_2(c_2)`. Record the three block choices (delete bit :math:`s` from :math:`c_s`) and all nine ordered pairs :math:`O_j(c_s)` after renumbering. Among unequal codes there are four distinct records, each occurring twice with opposite product signs. Equal records give identical contractions because one relabeling preserves all digit orders, maps, weights and blocks. They cancel. This finite check uses only bits and is independent of :math:`t`.

Counting the maps.
^^^^^^^^^^^^^^^^^^

Put :math:`z=t-1`. A leaf in slot :math:`s` requires its four active coordinates to differ from :math:`s`. The eight omission edges in that slot join each of its own two labels to each of the other four. Group the leaves by their omitted own label, forming two stars. For a star sum the live leaves once on the other five coordinates. At a full point needing both stars add them. Retain a point if every slot has at least one live leaf. The following rows give coefficients in ascending powers of :math:`z`.

.. container:: center

   +------------------------------+----+-----------+-------------+-------------+-------------+-------------+-------------+
   |                              | 1  | :math:`z` | :math:`z^2` | :math:`z^3` | :math:`z^4` | :math:`z^5` | :math:`z^6` |
   +==============================+====+===========+=============+=============+=============+=============+=============+
   | Retained points :math:`R`    | 16 | 168       | 372         | 312         | 114         | 18          | 1           |
   +------------------------------+----+-----------+-------------+-------------+-------------+-------------+-------------+
   | Sums per slot :math:`J_0`    | 0  | 104       | 364         | 376         | 146         | 22          | 1           |
   +------------------------------+----+-----------+-------------+-------------+-------------+-------------+-------------+
   | Points with a zero :math:`W` | 16 | 168       | 344         | 248         | 68          | 6           | 0           |
   +------------------------------+----+-----------+-------------+-------------+-------------+-------------+-------------+

To reproduce these counts enumerate :math:`\{0,1,2,*\}^6` with :math:`*` any ordinary coordinate. A retained word with :math:`i` ordinary coordinates contributes :math:`z^i` to :math:`R`, also to :math:`W` if it contains 0, and to the addition count of each slot having both star sums. A group of :math:`\ell>1` live leaves adds :math:`(\ell-1)z^{i-1}` when its omitted center has type :math:`*`. Filling that center with an ordinary point preserves the group and can only help other slots. Thus each needed projection is charged once.

The same four transformed blocks serve both orientations in a slot, since the active slot pair of each ordered digit is fixed. Extending one digit axis from :math:`t` entries to :math:`t+1` supported entries costs :math:`t-1` additions per fibre. At odd :math:`t` at most one scale is needed per fibre, either on an exceptional digit or on the sum. Let :math:`o=t\bmod 2`. Telescoping the four increases of the block volume gives the following forward budget per slot and total budget on side :math:`qk` with ordinary point products of side :math:`k`:

.. math::

   \begin{aligned}
    L&=J_0+4(t-1+o)((t+1)^4-t^4),\\
    C(t,k)&=k^2\big[R(2k-1)+3L+R-q^2+oW\big].
    \end{aligned}

The transpose adds :math:`R-q^2` sums by the live-wire argument of Appendix :ref:`A <cert>`. Unused wires may be dropped first. All test inputs matter since products span the output space. The product weight costs at most one combined constant scale per affected point. The identity lifts to square blocks by bilinearity, with :math:`Rk^3` variable products.

.. _edges-and-exact-finite-verification-of-theorem-cycles.:

Edges and exact finite verification of Theorem :ref:`6 <cycles>`.
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a box write :math:`E=T+xz` for its shifted bill. These bills add over any disjoint partition of the triples, including the cost of merging useful outputs. To handle an edge use the following constructive recurrence with :math:`a,b,c` the floors of the three half sizes and :math:`v=xyz-8abc`:

.. math:: E(x,y,z)=\min\{2xyz,\ 7E(a,b,c)+5(ab+bc+ca)+2v\}.

Omit the second option when any half vanishes. This uses one standard split on :math:`(2a,2b,2c)` and direct multiplication on the remaining triples. The split pays :math:`5,5,8` additions, and shifting costs changes 8 to :math:`8-7+4=5`.

For each distinct core side :math:`s=2t^2k`, :math:`20\le t\le48`, :math:`4\le k\le16`, retain the least :math:`C(t,k)`. For a given :math:`n` consider the four largest distinct sides below :math:`n` and the four smallest at least :math:`n`. For :math:`s\ge n` charge the full padded core. For :math:`s<n` put :math:`d=n-s` and pay

.. math:: C(t,k)+s^2+E(d,n,n)+E(s,d,n)+E(s,s,d)-n^2 .

The three boxes are disjoint, partitioned by the first coordinate outside the core. Take the cheapest of these eight constructions as :math:`U(n)`. The restriction to eight choices just specifies an upper bound.

The verifier enumerates all 24,573 integers from :math:`8192` through :math:`4(8192-1)=32764`. The entries below are upper bounds with denominator 10,000. The maximizing order of each ratio is 8255, where :math:`U=293\,705\,264\,469` and :math:`(t,k)=(32,4)`.

.. container:: center

   ======================================== ==== ==== ====
   Reference additions                      18   15   12
   ======================================== ==== ==== ====
   :math:`10000\,U(n)/H(n)`                 7583 7959 8373
   :math:`10000\,(U(n)+(205/16)n^2)/D(n-1)` 7600 7978 8395
   ======================================== ==== ==== ====

For a direct integer check replace :math:`D(s)` by :math:`7^j s^2(2s+(c-1)2^j)/8^j` at its first minimizing depth and cross multiply. In every column the second row times :math:`48/49` is below the first row. Theorem :ref:`5 <tail>` with :math:`N=8192` therefore proves the same bounds at all subsequent orders. This establishes Theorem :ref:`6 <cycles>`. The standard column uses standard edge splits throughout the base band. The same upper circuit is also compared with the cheaper reference charges in the other columns.
