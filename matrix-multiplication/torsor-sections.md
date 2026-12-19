# Multiplying matrix kernels on a genus-one torsor

Alexander Kolpakov's *Hidden prime orders from coincident curve values*, in the subsection “A genus-one torsor in a registered factor plane,” constructs a smooth genus-one model of the biquadratic $(1-au^2)v^2+cuv+bu^2-d=0$, acted on by its Jacobian. The following is a specialization over $\mathbb C$ for matrix multiplication. The choice of translation subgroup, interpolation bundle and trace is made here. The earlier tile-basis search uses a different group action.

## A four-point translation orbit

Take $a=b=1,c=0,d=4$. The smooth curve $C$ in $\mathbb P^1\times\mathbb P^1$ has equation
$$
(1-u^2)v^2+u^2-4=0.
$$
Projection to $u$ is a double cover branched at the four simple zeros and poles of $(4-u^2)/(1-u^2)$, namely $\pm2,\pm1$. These charts give a smooth genus-one curve. The transformations $s(u,v)=(-u,-v)$ and $t(u,v)=(2/u,2/v)$ are commuting involutions of $C$. The four coordinate corners, the only possible fixed points of $s$, lie off $C$. A fixed point of $t$ would have $u^2=v^2=2$, and one of $st$ would have $u^2=v^2=-2$. Neither satisfies the equation. Thus all three nonidentity elements are fixed-point-free. On a complex genus-one curve such an involution is translation by a nonzero two-torsion point: after choosing an origin, any nontranslation involution has linear part $-1$ and a fixed point because multiplication by two is surjective.

Take $p=(2,0)$. In the order $p,sp,tp,stp$ its orbit $D$ consists of $(2,0),(-2,0),(1,\infty),(-1,\infty)$. This is a torsor for the four translations. With $L=\mathcal O_C(1,1)$, the restrictions of the four homogeneous bidegree-$(1,1)$ monomials give the evaluation matrix
$$
E=\begin{pmatrix}
1&2&0&0\\1&-2&0&0\\0&0&1&1\\0&0&1&-1
\end{pmatrix}.
$$
Here $(u,v)=(U_1/U_0,V_1/V_0)$, the section order is $U_0V_0,U_1V_0,U_0V_1,U_1V_1$, and the representatives of $v=0,\infty$ are $(1:0),(0:1)$. Hence evaluation is invertible, with determinant 8. The resulting sections $e_j$ defined by $E^{-1}$ satisfy $e_j(p_k)=\delta_{jk}$ in these fiber frames.

## The missing contraction

Encode two arbitrary matrices by the sections
$$
K_A(P,Q)=\sum_{ij} A_{ij}e_i(P)e_j(Q),\qquad
K_B(Q,R)=\sum_{jk} B_{jk}e_j(Q)e_k(R).
$$
Pull back to the common middle point $Q$, multiply, and take the unnormalized trace over its four translates:
$$
K_{AB}(P,R)=\sum_{q\in D} K_A(P,q)K_B(q,R).
$$
Multiplication in each middle fiber here uses its chosen frame, which sends the square of that frame to 1. This suffices on the finite orbit without a global trivialization of $L^2$. Evaluating at $P=p_i,R=p_k$ now gives precisely $(AB)_{ik}$. Omitting the trace gives only a single middle-index contribution.

## What this costs

Evaluation at the orbit points followed by the trace uses 64 products. There is a matching lower bound for a precise family of implementations. Suppose each multiplication samples a product of one-variable sections in each input slot, and its output weights are also separated in the two endpoint indices. The three coefficient matrices of a gate then have rank at most one. Flatten the six coefficient indices by grouping $(A_{\rm row},B_{\rm row},C_{\rm col})$ against $(C_{\rm row},A_{\rm col},B_{\rm col})$, where $C$ denotes the output. A separated gate has rank at most one in this flattening. The desired tensor has entries
$$
\delta_{A_{\rm row},C_{\rm row}}\,
\delta_{B_{\rm row},A_{\rm col}}\,
\delta_{C_{\rm col},B_{\rm col}},
$$
so its flattening is $I_{64}$. Even arbitrary choices of evaluation points and scalar weights cannot drop this separated model to 63 products. The same argument yields $n^3$ for a grid of size $n$. It imposes no such lower bound on algorithms using nonseparable coefficient matrices or products mixing the inputs.

Two further constructions use operations outside this separated model. A determinant on pairs of translates gives the commutative pair formula. Interpolation on two registered orbits saves products across matrix blocks. [Paired sections](paired-sections.md) · [Two-orbit interpolation](two-orbit-interpolation.md)
