.. Generated from manuscript/balanced-products.tex by docs/generate.py

6. Retaining a gain through arbitrary orders
============================================

We now return to the full comparison family in Theorem :ref:`3 <depth>`. This section separates a general propagation theorem from a finite computer-assisted application that uses a larger collection of circuits.

.. container:: theorem
   :name: tail

   **Theorem 5**. Fix an integer :math:`N\ge17`. Put :math:`\lambda=410/(48-16)=205/16` and :math:`V(n)=U(n)+\lambda w n^2`. Suppose we have circuits of bill :math:`U(m)` with

   .. math:: V(m)\le\alpha D(m-1)\qquad (N\le m\le4(N-1)),\qquad 0<\alpha\le1 .

   Above this interval use :math:`\mathsf B` on side :math:`\lceil n/4\rceil` children. For all integers :math:`k\ge0` and :math:`n\ge 4^k(N-1)+1` the resulting bill obeys

   .. math::

      \frac{U(n)}{\text{cost of any allowed reference at }n}
       \le \alpha(48/49)^k .

.. container:: proof

   *Proof.* Write :math:`m=\lceil n/4\rceil`. For the recursive step, :math:`n\le4m` gives

   .. math:: V(n)\le48U(m)+(410+16\lambda)wm^2=48V(m).

   On the other hand :math:`n-1\ge4(m-1)` gives :math:`D(n-1)\ge49D(m-1)` by monotonicity and Theorem :ref:`3 <depth>`. Thus each step contracts :math:`V(n)/D(n-1)` by a factor at most :math:`48/49` relative to the child. The first band contains exactly the integer sides from :math:`N` up to the start of the next band minus one. Since :math:`m-1=\lfloor(n-1)/4\rfloor`, an order in the stated range makes at least :math:`k` steps before entering the first band. Put :math:`\beta=\alpha(48/49)^k`. Then

   .. math::

      U(n)\le\beta D(n-1)-\lambda w n^2
       \le\beta(D(n)-cw n^2)=\beta H(n)

   because :math:`\lambda\ge c\beta`. Apply the lower bound. ◻

Finite application and its dependencies.
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The next table combines two constructions. The three real entries starting at 8192 are proved independently in Section :ref:`7 <sixcase>`. The remaining entries use the following finite circuit dossier. Theorem :ref:`4 <replace>` and the balance and propagation proofs require none of these data. For :math:`256\le n\le16384` use the sum of the linear and product counts in the respective real or complex row of ``selected-pairs.tsv``. These rows choose different formulas by order, including translated sections and partial expansions with shared linear maps. The file’s SHA-256 is

.. container:: center

   ``ceae1fa63b033102aa4b38a2fe353f81a4ec842eb26cc2364a6343422fef4863``.

For :math:`16385\le n\le49148`, use the minimum of :math:`rU(m)+wa m^2`, :math:`m=\lceil n/d\rceil`, over the square steps :math:`(d,r,a)` of ``path_prices.steps(closing=True,gauge=True)`` with :math:`2\le d\le64`. Here :math:`a` is the independent linear cost of the step, with no discount for sharing across children. The minimum is over available constructions only. Every child has side at least 257 and strictly smaller than :math:`n`. Use Theorem :ref:`5 <tail>` at :math:`N=12288` for all remaining orders.

.. container:: center

   ========== ===== ===== ===== ======= ===== =====
   \          Real              Complex
   ---------- ----------------- -------------------
   From order 18    15    12    18      15    12
   512        12.59 8.68  4.27  7.58    3.64  —
   1,024      15.92 12.10 7.79  10.38   6.53  0.83
   2,048      17.49 13.72 9.48  11.79   7.73  2.35
   4,096      19.31 15.95 11.28 13.92   10.83 4.92
   6,144      21.52 17.97 13.04 18.47   14.91 10.60
   8,192      24.17 20.41 16.27 20.80   17.94 12.50
   12,288     25.93 23.03 18.09 22.91   19.74 15.16
   49,149     27.32 24.47 19.61 24.39   21.28 16.80
   ========== ===== ===== ===== ======= ===== =====

Entries are guaranteed percentages saved relative to the specified reference charges, rounded down. The dash leaves that comparison open. For the dossier entries compute the largest :math:`U(n)/H(n)` from each starting order through 49,148. With :math:`j` the minimizing depth, all comparisons use integers after multiplying :math:`D(n)` by :math:`8^j`, giving :math:`7^j n^2(bn+w(c-1)2^j)`. In the band :math:`12288\le m\le49148` also compute the maximum of :math:`V(m)/D(m-1)`. Upper bounds for these six maxima in column order are

.. math::

   (\alpha_1,\ldots,\alpha_6)
    = (7419,7710,8206,7718,8036,8493)/10000.

Each :math:`\alpha_i(48/49)` is already below the finite maximum for the row starting at 12,288. This verifies the infinite extension of every earlier dossier entry. The last row follows from :math:`k=1` and the rounded :math:`\alpha_i`. The specific scaling of the ratio relies on charging all reference children. Device time requires separate measurements.

Reproduction.
^^^^^^^^^^^^^

The short verifier ``check_printed.py`` expands the appendix directly. For the finite application, run ``check_pairs.py`` for the shared maps, ``select_pairs.py`` to reproduce the finite selection, and ``integer_depth.py`` to compare the resulting bills. All four run in ``matrix-multiplication`` with ``python3 -B -S``. The comparison uses the dossier’s circuit identities and prices as inputs. The final integer comparison alone cannot certify those identities.
