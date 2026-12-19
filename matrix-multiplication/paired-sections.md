# An alternating section that realizes the commutative pair formula

A two-point determinant on a product of complex genus-one curves realizes **21, 46 and 85 scalar multiplications** at sizes 3, 4 and 5. After cancellation its linear factors and signed output coefficients agree gate for gate with the square circuit in this repository. The curve and orbit interpolation come from the preceding torsor example. The determinant, normalization and translated trace below are a matrix construction. The product savings come from Rosowski's commutative pairing and sharing across outputs. [Orbit and evaluation frames](torsor-sections.md) · [Square circuit](commutative.py) · [Rosowski](https://arxiv.org/abs/1904.07683)

## An alternating determinant with a known factor

Let $D$ be a free orbit of $n$ translations by a group $H$ on a complex genus-one curve $X$. Choose fiber frames and a line bundle $L$ for which evaluation on $D$ is an isomorphism. One can take any degree-$n$ bundle $L$ distinct from $\mathcal O_X(D)$ in $\operatorname{Pic}^n(X)$. Then $L(-D)$ has degree zero and no nonzero section, and $h^0(L)=n$. Take sections $S,T$ of $L$ evaluating to $1,\lambda_j$ at $p_j\in D$, where the constants $\lambda_j$ are pairwise distinct. The functions $a_i(p_j)=A_{ij}$ and $b(p_j,p_k)=B_{jk}$ interpolate to sections of $L$ and $L\boxtimes L$, respectively.

Put $G(P,Q)=b(Q,P)$ and $F_i(P,Q)=a_i(P)S(Q)+G(P,Q)$. For any $F$ in $H^0(X^2,L\boxtimes L)$ form the pair of sections $U(P,Q)=S(P)F(P,Q)$ and $V(P,Q)=T(P)F(P,Q)$. Their determinant on the two orders of the pair is

$$
\begin{aligned}
\mathcal A_F(P,Q)
 &= U(P,Q)V(Q,P)-V(P,Q)U(Q,P)\\
 &= \underbrace{(S(P)T(Q)-T(P)S(Q))}_{\Delta(P,Q)}
         F(P,Q)F(Q,P).
\end{aligned}
$$

This identity holds globally in $L^3\boxtimes L^3$. Swapping the points changes the sign, and the section vanishes on the diagonal. At distinct sample points $\Delta(p_j,p_k)=\lambda_k-\lambda_j\ne0$. Cancelling $\Delta$ **symbolically, before evaluation**, leaves the symmetric product $N_F(P,Q)=F(P,Q)F(Q,P)$. Its sampled value requires one input-dependent scalar multiplication. A general two-point determinant involves two such products. Here the known common factor permits a single multiplication.

## A translated trace and its correction

For a sampled row $i$ and point $j$, write $k$ for the label of $p_j+g$. The finite sum over $g\in H\setminus\{0\}$ runs through each $k\ne j$ once. Use the normalized section values in the sampled frames to obtain

$$
(AB)_{ij}=
 A_{ij}\!\left(B_{jj}-\sum_{k\ne j}(A_{ik}+B_{jk})\right)
 +\sum_{g\ne0}\big(N_{F_i}(p_j,p_j+g)-N_G(p_j,p_j+g)\big).
$$

Indeed the summand at $(j,k)$ expands to $A_{ik}B_{kj}+A_{ij}(A_{ik}+B_{jk})$. Reversing the pair uses the same products in output $(i,k)$. The $N_G$ product is also shared by every row.

This sum is the punctured trace of translation in the **second** variable. More explicitly, divide $N_{F_i}-N_G$ by $S(P)^2 S(Q)^2$ to obtain a rational function $h$ regular at every sampled pair. For the quotient $\pi:X\to X/H$, the pullback of the field trace of $h(P,\cdot)$ at $Q$ is $\sum_{g\in H}h(P,Q+g)$. Set $P=Q=p_j$ and subtract $h(p_j,p_j)$ to obtain the displayed punctured sum. This uses only the chosen trivialization on an open set containing $D$.

The middle and output label sets can be different $H$-torsors. The formula uses an equivariant bijection between them to interpret the swapped $B$ entries. Choosing origins on both specifies that bijection. A common translation of the two origins preserves it. Changing either origin also works if every use of the bijection, including the output addressing, changes coherently. An unmatched permutation $P$ between the middle labels of $A$ and $B$ gives $APB$. It agrees with $AB$ for a given pair exactly when $A(P-I)B=0$, and for all pairs exactly when $P=I$.

## Gate counts and an exact fixture

| Size | Row corrections | Mixed pair products | Shared pure-$B$ products | Total |
|---:|---:|---:|---:|---:|
| 3 | 9 | 9 | 3 | **21** |
| 4 | 16 | 24 | 6 | **46** |
| 5 | 25 | 50 | 10 | **85** |

With $h=\binom n2$ the three counts are $n^2,nh,h$. These count products of input-dependent scalar forms. The construction compiles directly to the sampled coefficients. Interpolation, input-independent constants and addition counts are outside this scalar product count.

For the size-3 verifier fixture, take row $i=1$ of $A$ to be $(3,3,1)$ and the rows of $B$ to be $(1,2,5),(3,1,1),(5,0,-3)$. At $j=0$, the mixed-minus-pure values are $30-6$ and $48-25$. The row correction is $-30$, giving $17=3\cdot1+3\cdot3+1\cdot5$. The script evaluates both orders of the unsimplified determinant and checks the diagonal zeros. It also expands every compiled output as a polynomial, checks every signed gate against the square circuit for every origin, and tests all pairs of middle and output origins on the fixture. At size 4 it exercises both cyclic and Klein four translations. Run from the repository root with `python3 -B matrix-multiplication/paired_sections.py`. [Exact verifier](paired_sections.py)

The numerical values off the diagonal carry information that incidence alone discards. Simultaneously scaling $A,B$ by a nonzero scalar preserves all zeros of the mixed and pure determinant sections and scales $AB$ by the square of that scalar. Taking positive powers preserves those zero patterns, so their incidence records still cannot determine the product. The construction uses the normalized section values. Its mixed products use both inputs in each factor, outside the separately bilinear sampling model.
