.. Generated from manuscript/balanced-products.tex by docs/generate.py

3. Orbit minimum and equality
=============================

For each slot let

.. math::

   L_s=\sum_i\frac{w_i M_{si}M_{si}^{T}}{\|M_{si}\|_{\mathrm F}^2},
    \qquad R_s=\sum_i\frac{w_i M_{si}^{T}M_{si}}{\|M_{si}\|_{\mathrm F}^2}.

Assume all factors are nonzero. Call a formula balanced if :math:`L_s=R_s=(J/d)I` for every :math:`s`. Tensor products multiply :math:`J`, since Frobenius norms multiply. They also take each Gram matrix to the Kronecker product of its counterparts by distributing the two sums.

.. container:: theorem
   :name: orbit

   **Theorem 2**. Any product of digits :math:`\mathsf B` and :math:`\mathsf Q` minimizes :math:`J` over its full compatible basis orbit, including changes mixing the digits. Equality holds exactly when each vertex change is a nonzero scalar times an orthogonal matrix. Here

   .. math:: J(\mathsf B)=512,\qquad J(\mathsf Q)=200/9,\qquad J(\mathsf S)=32.

.. container:: proof

   *Proof.* Appendix :ref:`A <cert>` proves the balanced identities for :math:`\mathsf B`. For :math:`\mathsf Q`, the trace term weighs :math:`8` and each triangle weighs :math:`(4/3)^3` since :math:`\|q_i\|^2=2/3` and :math:`\|q_j-q_i\|^2=2`. Both Grams are invariant under rotation by :math:`120^\circ`, which permutes the summands. A real symmetric two-by-two matrix with this invariance is scalar. Its trace is :math:`J`. The displayed :math:`\mathsf S` formulas give one weight of 8 and six of 4. Thus all the claimed products of balanced digits are balanced.

   Write any further change as :math:`P_s=e^{H_s}O_s` by polar decomposition, where :math:`H_s` is real symmetric and :math:`O_s` orthogonal. Remove the orthogonal factors, which preserve each norm. Interpolate by replacing each :math:`H_s` with :math:`tH_s`. In orthonormal eigenbases of the three :math:`H_s`, each matrix entry acquires a factor :math:`e^{t(h_{s+1,b}-h_{s,a})}`. Each coordinate :math:`x_\ell` of the ordered list :math:`\big(\bigotimes_s M_{si}\big)_i` therefore becomes :math:`e^{t\lambda_\ell}x_\ell` for a real number :math:`\lambda_\ell`. Differentiating the norms in the original basis gives

   .. math::

      2\sum_\ell x_\ell^2\lambda_\ell=J'(0)
       =2\sum_s\operatorname{tr}\big(H_s(R_{s-1}-L_s)\big)=0.

   Since :math:`e^u\ge1+u`, we obtain the quantitative bound

   .. math::

      J(1)-J(0)
       =\sum_\ell x_\ell^2(e^{2\lambda_\ell}-1)
       \ \ge\ \sum_\ell x_\ell^2(e^{\lambda_\ell}-1)^2\ \ge 0.

   Indeed the difference is :math:`2\sum_\ell x_\ell^2(e^{\lambda_\ell}-1-\lambda_\ell)`. The right side measures squared displacement of the ordered tensor terms after removal of the orthogonal factors.

   Equality forces every term to be unchanged. Equality of two nonzero simple tensors implies corresponding factors are proportional, by contracting the other slots against linear forms. Thus each column space of :math:`M_{si}` is invariant under :math:`e^{-H_s}`. In particular every rank-one column line is an eigenline of :math:`H_s`.

   In each slot of :math:`\mathsf B`, Appendix :ref:`A <cert>` gives a spanning set of rank-one column lines connected by nonorthogonality. That is, the graph joining lines with nonzero inner product is connected. For :math:`\mathsf Q` the three lines of the :math:`q_i` have this property. In a tensor product all combinations of these lines occur, span the product space, and remain connected by varying one coordinate at a time. Eigenvectors with distinct eigenvalues of a symmetric matrix are orthogonal. Thus every :math:`H_s` is scalar. Conversely vertex scalars cancel in each weight, and orthogonal changes preserve the norms. ◻

Meaning for error.
^^^^^^^^^^^^^^^^^^

Assume independent, centered real inputs with identity covariance in vectorized coordinates. Conditioned on the inputs, let relative product perturbations :math:`\varepsilon_i` have mean zero and covariance :math:`\sigma^2 I` for a common :math:`\sigma>0`. Keep the linear operations exact. Then

.. math::

   \mathbb E\|\Delta\|_{\mathrm F}^2
    =\sigma^2\sum_i
    \mathbb E\langle M_{0i},X_0\rangle^2\,
    \mathbb E\langle M_{1i},X_1\rangle^2\,\|M_{2i}\|_{\mathrm F}^2
    =\sigma^2 J .

Conditioning removes cross terms and isotropy evaluates the two moments. A common classical leaf at side :math:`m` multiplies each :math:`J` by :math:`m^3`, since it has :math:`m^3` unit terms. The ratios of root mean square errors of :math:`\mathsf G,\mathsf{QG}` to :math:`\mathsf S^3` are therefore :math:`1/\sqrt2` and :math:`5/(6\sqrt2)`. Against the balanced :math:`\mathsf Q^3` instead, :math:`\mathsf{QG}` has ratio :math:`18\sqrt2/25>1` while using 336 instead of 343 block products. Orbit optimality leaves other decompositions open. FP32 also rounds the linear maps and the accumulations. The formula concerns the square root of a ratio of second moments, with no worst-case guarantee on individual inputs. For other accuracy criteria see :ref:`[10] <bib-accuracy>` :ref:`[11] <bib-accuratefour>`.
