.. Generated from manuscript/balanced-products.tex by docs/generate.py

4. A lower envelope that allows independent stopping
====================================================

For real data put :math:`w=1` and :math:`b=2`. For Cartesian complex data put :math:`w=2` and :math:`b=6`. Let :math:`c\in\{4,5,6\}`. A rectangular problem :math:`(x,y,z)` multiplies an :math:`x\times y` matrix by a :math:`y\times z` matrix. All sizes are positive integers. The reference is any finite tree of the following operations with independent child charges.

- Stop for at least :math:`bxyz-wxz`. This gives the classical real bill and discounts ordinary complex products.

- Split into seven children with dimensions at least the rounded-up halves :math:`A,B,C` of :math:`x,y,z`, paying at least :math:`w[(c-1)(AB+BC+AC)+3AC]` extra. For :math:`c=6` the standard schedules pay :math:`5,5,8` block additions on the two inputs and output. For :math:`c=5` the Winograd schedules pay :math:`4,4,7`. The choice :math:`c=4` grants a further discount.

- Partition the index triples into disjoint rectangular boxes :math:`(x_i,y_i,z_i)`. Pay for each child and at least :math:`w(\sum_i x_i z_i-xz)` to add its useful outputs.

- Pad any dimensions, paying the full padded bill and cropping freely. A complex product may instead use three real products of the same shape and at least :math:`xz` extra operations.

This includes independent edge strips and unequal stopping depths. Sharing transforms between children below the stated charges, specialized rectangular identities and pruning within a charged call can take a circuit outside the family.

.. container:: theorem
   :name: depth

   **Theorem 3**. Write :math:`r=7/8`, :math:`u=7/4`, :math:`a=w(c-1)`. Every reference bill is at least

   .. math::

      H(x,y,z)=\min_{j\ge0}\left[bxyz\,r^j+
       \frac a3(xy+yz+xz)(u^j-1)\right]-wxz,
       \qquad j\in\mathbb Z.

   For squares abbreviate :math:`H(s,s,s)` by :math:`H(s)` and put :math:`D(s)=H(s)+cws^2`. Then

   .. math:: D(s)=\min_{j\ge0}\{ bs^3r^j+as^2u^j\}.

   The first minimizing :math:`j` is the least with :math:`bs\le6a\,2^j`, and :math:`D(4s)=49D(s)` for :math:`s\ge16` at unit prices. The real lower bound also holds when a variable product costs :math:`p>0` and :math:`b=1+p`, with additions still costing one.

.. container:: proof

   *Proof.* Induct on the tree. Depth zero gives the stopping bound. Each branch of :math:`H` increases in :math:`y` for all positive sizes. Once :math:`y\ge1`, the coefficient of :math:`x` in that branch satisfies

   .. math::

      byz\,r^j+(a/3)(y+z)(u^j-1)-wz
       \ge wz(r^j+u^j-2)\ge0,

   since :math:`b\ge w`, :math:`a/3\ge w` and :math:`ru>1`. The same holds for :math:`z`. This proves monotonicity for padding. It also permits rounding the three half sizes up, starting with :math:`y/2` even if :math:`y=1`.

   At the exact halves the split charge plus seven copies of :math:`H` equals the same minimum with :math:`j\ge1`. This follows by replacing :math:`j` by :math:`j+1` and using :math:`r=7/8`, :math:`u=7/4`. Rounding can only increase the bound. For tiling, :math:`(H+wxz)/(xyz)` is nonincreasing in each dimension, since every branch has that property. Each child’s shifted cost per triple thus dominates the parent’s. Sum over child volumes and subtract :math:`wxz` once. For complex conversion, the volume coefficient triples and the surface coefficient doubles, so :math:`H_2(x,y,z)\le3H_1(x,y,z)+xz` at the unit prices of the two fields.

   On a square, each successive difference in :math:`D` has the sign of :math:`6a\,2^j-bs`, giving the stated cutoff. At :math:`s\ge16` the first minimizing depth at :math:`4s` is exactly two larger for the unit prices since :math:`6a/b\le15`. Substitution proves the scaling law there. For arbitrary prices the same law holds whenever :math:`s\ge6a/b`. Also :math:`H(s)/s^2` is nondecreasing by the formula for :math:`D`. ◻
