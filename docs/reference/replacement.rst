.. Generated from manuscript/balanced-products.tex by docs/generate.py

5. A replacement with no large circuit table
============================================

Consider the real subfamily with direct stopping, padding and standard splits only, at their stated costs. Let :math:`S_c(n)` be its minimum for :math:`c=6` or for a 15-addition Winograd split with :math:`c=5`. For clarity, the latter uses :math:`s=c'+d`, :math:`t=f-e`, :math:`u=s-a`, :math:`v=h-t` with :math:`c'` the lower-left entry of the left matrix. Its seven products and seven reconstruction additions are

.. math:: (p_1,\ldots,p_7)=(ae,bg,(b-u)h,d(v-g),st,uv,(a-c')(h-f)),

.. math::

   r=p_1+p_6,\quad z=r+p_7,\qquad
    (p_1+p_2,(r+p_5)+p_3,z-p_4,z+p_5).

Expansion gives the ordinary product. There are four pre-additions on each input.

.. container:: theorem
   :name: replace

   **Theorem 4**. For every integer :math:`n\ge1024`, put :math:`m=\lceil n/4\rceil`. Using :math:`\mathsf B` over 48 children of cost :math:`S_c(m)` saves at least the following percentages of :math:`S_c(n)`.

   .. container:: center

      ================ ===== ===== ===== ===== =====
      Every order from 1,024 2,048 4,096 6,144 8,192
      ================ ===== ===== ===== ===== =====
      Standard         0.75  1.30  1.62  1.73  1.80
      Winograd         0.48  1.15  1.53  1.68  1.75
      ================ ===== ===== ===== ===== =====

.. container:: proof

   *Proof.* The minimum with at most :math:`j` splits on each path is nondecreasing in size, by induction from the direct cost. Padding cannot reduce that minimum. Passing to unrestricted depth therefore gives

   .. math:: S_c(n)=\min\{(2n-1)n^2,\ 7S_c(t)+3ct^2\},\qquad t=\lceil n/2\rceil .

   At :math:`n\ge39` even splitting once into direct children beats stopping. Indeed the direct cost at :math:`2t-1` minus that split is :math:`2t^3-(21+3c)t^2+16t-3>0` for :math:`t\ge20`. Thus the top two splits occur throughout the stated range. Put :math:`h=S_c(m)/m^2` and :math:`z=3c(7+(t/m)^2)`. The old and new costs divided by :math:`m^2` are :math:`49h+z` and :math:`48h+410` respectively. The fraction saved,

   .. math:: f(h,z)=\frac{h+z-410}{49h+z},

   increases in :math:`z` and in :math:`h`, since :math:`49\cdot410-48z>0` for :math:`z\le198`. For a column beginning at :math:`4M`, we have

   .. math:: h\ge H(M)/M^2,\qquad z\ge3c\big(7+(2-1/M)^2\big).

   Here :math:`H(m)/m^2` is nondecreasing by the proof of Theorem :ref:`3 <depth>`, and :math:`t\ge2m-1`. Substitution and rounding down gives the table. For example at :math:`M=1024` the minimizing depth is 7 and the :math:`h` bounds are :math:`17196099/16384` and :math:`4097235/4096` respectively. ◻
