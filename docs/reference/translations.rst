.. Generated from manuscript/balanced-products.tex by docs/generate.py

2. Three translations and a balanced digit
==========================================

For a formula of order :math:`d` write the scalar identity as

.. math::

   \operatorname{tr}(X_0X_1X_2)=\sum_{i=1}^r\prod_{s=0}^2\langle M_{si},X_s\rangle,
    \qquad \langle M,X\rangle=\operatorname{tr}(M^T X).

Thus the output coefficient is :math:`M_{2i}^T`. Define :math:`w_i=\prod_s\|M_{si}\|_{\mathrm F}^2` and :math:`J=\sum_i w_i`. Indices of slots are taken modulo three. Compatible changes :math:`M_{si}\mapsto P_s^{-1}M_{si}P_{s+1}` with :math:`P_s\in\mathrm{GL}_d(\mathbb R)` preserve the identity, since the corresponding substitutions :math:`P_s^{-T}X_s P_{s+1}^T` cancel inside the trace. One can independently scale each triple of factors by three nonzero numbers of product one without changing the term or :math:`J`.

Take a three-point set with a free transitive cyclic action, with no preferred origin. In the zero-sum plane of real functions on this set, let :math:`q_i` be the projection of coordinate vector :math:`i`, in orthonormal coordinates. Then

.. math::

   \sum_iq_i=0,\qquad \sum_iq_i q_i^T=I,\qquad
    q_i^T q_j=\delta_{ij}-1/3.

The three-point digit :math:`\mathsf Q` uses the trace triple :math:`(I,I,I)` and the six oriented triangles of distinct points with factors :math:`D_{ij},D_{jk},D_{ki}`, where :math:`D_{ij}=q_i(q_j-q_i)^T`. Each form takes an evaluation difference at two translates. This is the simplex identity of Grochow and Moore :ref:`[7] <bib-gm>`.

To prove it, sum the triangle terms over all triples, including the zero terms with a repeated index. Expand the three differences. Three forward evaluations give :math:`\operatorname{tr}(X_0X_1X_2)` by the resolution of the identity. Three diagonal choices give :math:`-\prod_s\operatorname{tr}(X_s)`. In any mixed choice some forward edge follows a diagonal choice. Its initial index occurs only once, so summing that index gives zero. Adding the trace triple proves the identity.

For a direct comparison with :math:`\mathsf S`, put :math:`P=[q_0,-q_1]`. Under :math:`M\mapsto P^{-1}MP` the six forms in order :math:`01,02,10,12,20,21` become

.. math:: -a-b,\quad -a,\quad -c-d,\quad -d,\quad c-a,\quad b-d .

The triangles :math:`102,021,120,012,201,210` give terms 2 through 7 of :math:`\mathsf S` with cancelling signs, and the trace gives term 1. Thus the second measured variant :math:`\mathsf{QG}=\mathsf Q\otimes\mathsf B` is in the compatible basis orbit of :math:`\mathsf G`. The translation construction changes the coordinates and the perturbation coefficient. The single product removed in each group comes from :math:`\mathsf B`.
