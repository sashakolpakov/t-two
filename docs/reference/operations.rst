.. Generated from manuscript/balanced-products.tex by docs/generate.py

1. Which operations change?
===========================

Suppose we have room for the two matrices and their product, but only a little more than that for intermediate results. We can cut the output into strips. Computing the next strip then means going back to some of the same input sums. Or we can work through the product once and decide, sum by sum, which ones deserve the space. At order 10240 this choice reversed the outcome of our comparison with Strassen. Section :ref:`17 <direct>` gives the two schedules and the measurements.

There is a smaller question behind this example. Suppose a new formula replaces 49 products by 48. How large must each product be before the extra additions pay for themselves? We begin with this case because the answer can be checked by hand. We then let the competing algorithm choose its stopping depths, derive the six-label construction in Section :ref:`7 <sixcase>`, and return to the cost of moving intermediate results. The distinction between a block product and a scalar product matters throughout.

Let :math:`\mathsf S` denote the standard seven-product split :ref:`[6] <bib-strassen>`. Write :math:`A=(a,b,c,d)` and :math:`B=(e,f,g,h)` in row-major order. The products are

.. math:: (a+d)(e+h),\ (c+d)e,\ a(f-h),\ d(g-e),\ (a+b)h,\ (c-a)(e+f),\ (b-d)(g+h).

Writing these as :math:`p_1,\ldots,p_7`, the output in the same order is

.. math:: (p_1+p_4-p_5+p_7,\ p_3+p_5,\ p_2+p_4,\ p_1-p_2+p_3+p_6).

Expansion gives :math:`AB` and the two input maps and output map use :math:`5+5+8=18` additions. Our order-four digit :math:`\mathsf B` is a balanced representative of the real rank-48 construction in the Lille catalogue :ref:`[9] <bib-lille>` :ref:`[8] <bib-dps>`. The count 48 is inherited. Appendix :ref:`A <cert>` specifies every wire of the chosen representative.

A real addition, subtraction, variable product or fixed nonunit scale costs one, a sign or copy costs zero and a fused multiply-add costs two. A digit with :math:`r` products and :math:`a` linear operations applied to blocks of side :math:`m` costs :math:`rC(m)+am^2`, where :math:`C` is the child bill. This follows by applying each scalar linear gate to all positions in its block. Every product has its left input before its right input, so the identities remain valid for square blocks. The trace notation below is used to certify the scalar coefficient tensor.

.. container:: theorem
   :name: small

   **Theorem 1**. At order :math:`8m` with ordinary real leaves of side :math:`m`, replace :math:`\mathsf S^3` by :math:`\mathsf G=\mathsf S\otimes\mathsf B`, outer digit first. The variable product saving is :math:`7m^3`, the total saving is :math:`(14m-1491)m^2`, and the linear saving including dot-product additions is :math:`(7m-1491)m^2`.

.. container:: proof

   *Proof.* Two inner standard splits cost :math:`49C(m)+198m^2` and :math:`\mathsf B` costs :math:`48C(m)+410m^2` by Appendix :ref:`A <cert>`. Each outer split adds :math:`18(4m)^2`. Substituting :math:`C(m)=(2m-1)m^2` gives bills :math:`(686m+1331)m^2` and :math:`(672m+2822)m^2`. Subtract the variable products from the difference to get the last claim. ◻

The total improves for :math:`m\ge107` and both counts improve for :math:`m\ge214`. Common padding to :math:`8\lceil n/8\rceil` preserves these bill differences for full padded calls. For example, at :math:`n=8192` the bills are :math:`737\,982\,545\,920` and :math:`724\,513\,587\,200`.
