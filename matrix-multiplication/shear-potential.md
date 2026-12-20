# Making one block vanish along the outgoing border

For a LITA base of side $2d$ over $\mathbb R$ or $\mathbb C$, $d\ge5$,
one can keep the ordinary adjusted entries of the [pinned lift](fixed-origin.md)
and make $Y_2(i,d)$ vanish for every $i<d$. The new factors are the
old factors evaluated on a common conjugation of the three trace slots.
This preserves the product tensor, the exceptional pair and the signed
repetitions of the [ordinary paths](path-sharing.md).

## The starting coordinates

In one slot write $x=MS$ with $S=\operatorname{diag}(I_d,-I_d)$ and
blocks $x_0,x_1,x_2,x_3$ in row-major order. Use ordinary labels
$0\le i,j<d$, closing label $d$, $t=d-2$ and $\alpha=1/(2t)$. Set
$$
 \rho_i=x_0(i,i),\quad W_i=x_3(i,i),\quad u_i=x_1(i,i),\quad
 s=\sum_i\rho_i,\quad r=s/t,\quad q=\sum_i W_i/t .
$$
Define four path forms, including on the diagonal, by
$$
 A_{ij}=x_0(i,j)-\rho_i,\quad C_{ij}=x_3(i,j)-W_j,\quad
 B_{ij}=x_1(i,j)-C_{ij},\quad E_{ij}=x_1(i,j)-A_{ij}.
$$
Write $\bar c_{ij}=x_2(i,j)-x_2(j,j)$ and take
$3g=B_{01}-A_{01}+\bar c_{01}+\bar c_{10}$ at the pin.
The free-origin version takes $g=0$ and keeps the full path at $(0,1)$.
Put $c_i=x_2(i,i)+g$. For $i\ne j$ the old adjusted tuple is
$$
 Y(i,j)=(a,b,c,f),\qquad c=x_2(i,j)-c_j,\quad
 a=A_{ij}-c,\quad b=B_{ij}-a,\quad f=C_{ij}-c.
$$
The diagonal path forms are $(0,u_i,0,u_i)$. Define
$$
 (a_i,b_i,h_i,p_i)=\alpha\sum_j(A_{ji},B_{ij},C_{ij},E_{ji}),
 \qquad K=\alpha\sum_i(b_i+h_i)=\alpha^2\sum_{i,j}x_1(i,j).
$$
With $\delta=K+(r+q)/2+g$, $m_i=c_i+\delta$ and $v_i=W_i-m_i$,
the starting border, before slot weights, is
$$
\begin{aligned}
 Y(i,d)&=(b_i-\rho_i,b_i+\rho_i,h_i,h_i),\\
 Y(d,i)&=(a_i+m_i,p_i+v_i,a_i-m_i,p_i-v_i),\\
 Y(d,d)&=(2K+q+g,-g,-q-r-g,2K+r+g).
\end{aligned}
$$

## The common conjugation

Let $J$ be the all-ones $d\times d$ matrix and
$H=\left(\begin{smallmatrix}I&0\\ \alpha J&I\end{smallmatrix}\right)$.
Sending $M$ to $HMH^{-1}$ in each slot preserves $\operatorname{tr}(PQZ)$
by cancellation. Since $SH^{-1}S=H$, its signed matrix is $x^*=HxH$.
Block multiplication gives
$$
\begin{aligned}
 x_0^*&=x_0+\alpha x_1J,& x_1^*&=x_1,\\
 x_2^*&=x_2+\alpha Jx_0+\alpha x_3J+\alpha^2Jx_1J,&
 x_3^*&=x_3+\alpha Jx_1 .
\end{aligned}
$$
Thus the row differences $A$ and column differences $C$ are unchanged,
as are $B,E,u$, the four path sums and $K$. Also
$\bar c^*_{ij}=\bar c_{ij}+h_i-h_j$, so the two changes in the pin
cancel and $g^*=g$. In particular the exceptional middle factor
$$
 \pi_{01}=Y_1(0,1)+Y_2(1,0)-g=B_{01}-A_{01}+\bar c_{01}+\bar c_{10}-3g
$$
remains zero at the pin.

For the remaining diagonal data substitution gives
$$
\begin{aligned}
 \rho_i^*&=\rho_i+b_i+h_i,& W_i^*&=W_i+a_i+p_i,\\
 r^*&=r+2K,& q^*&=q+2K,\\
 c_i^*&=c_i+a_i+h_i+(r+q)/2+K .
\end{aligned}
$$
Indeed the column sum of $x_0$ times $\alpha$ is $a_i+r/2$,
and the row sum of $x_3$ times $\alpha$ is $h_i+q/2$.
Writing $T=4K+r+q+g$ now gives
$m_i^*=c_i+a_i+h_i+T$ and $v_i^*=W_i+p_i-c_i-h_i-T$.

## A potential on the ordinary labels

Choose $\lambda_i=h_i$ for $i<d$, $\lambda_d=0$ and
$\sigma=(1,-1,-1,1)$. Define
$$
 \widehat Y_b(i,j)=Y_b^*(i,j)+\sigma_b(\lambda_i-\lambda_j).
$$
On ordinary edges this exactly cancels the change in $c$ and hence
in $a,b,f$. Substitution in the starred starting border gives
$$
\boxed{\begin{aligned}
 \widehat Y(i,d)&=(-\rho_i,\ 2b_i+\rho_i,\ 0,\ 2h_i),\\
 \widehat Y(d,i)&=(2a_i+c_i+T,\ W_i+2p_i-c_i-T,\ -c_i-T,\ c_i+T-W_i),\\
 \widehat Y(d,d)&=(4K+q+g,\ -g,\ -T,\ 4K+r+g).
\end{aligned}}
$$
All right-hand sides use the original data. These identities allow
evaluation without materializing a conjugated matrix.

## Verification of every family under the potential

The following changes are relative to the **starred** lift. A pure
triangle sums one block around a cycle. A mixed triangle has the form
$Y_a(i,j)+Y_c(j,k)-Y_b(k,i)$ for $(a,c,b)=(2,1,0)$ or $(1,2,3)$.
In either case all three differences
have the same coefficient and telescope, also on closing triangles.
The uniform weight of each completed factor preserves this cancellation.

For $b=0,3$ denote the ordinary row and column margins by $R_b(i),L_b(i)$.
Each is the sum over the other ordinary labels plus $-t$ times the
border entry. The closing row and column are
$$
 R_b(d)=\sum_{j<d}Y_b(d,j)-tY_b(d,d)+g,\qquad
 L_b(d)=\sum_{j<d}Y_b(j,d)-tY_b(d,d)-g .
$$
For example the new closing columns are
$-s-t\widehat Y_0(d,d)-g$ and $2\sum_i h_i-t\widehat Y_3(d,d)-g$.
Put $\Lambda=\sum_i\lambda_i$ and $D_i=2\lambda_i-\Lambda$,
including $D_d=-\Lambda$. Since $d-t=2$, the changes are
$\Delta R_b(i)=D_i$, $\Delta L_b(i)=-D_i$ for every label.
Consequently $2Y_b(j,i)-R_b(j)-L_b(i)$ is invariant. The four path
forms, $u_i$ and $\pi_{ij}=Y_1(i,j)+Y_2(j,i)-g$ are invariant as well.
These cover the ordinary paths, including the surviving end terms
at $(0,1)$ and all cyclic rotations.

For the [closing factors](preweighted_boundary.py) suppress their common
slot weight and write $(a,b,c,f)=Y(i,d)$, $(a',b',c',f')=Y(d,i)$.
The changes are $\lambda_i\sigma$ and $-\lambda_i\sigma$, respectively.
Up to invariant corner and origin terms the four margin expressions are
$$
\begin{aligned}
 &R_3(d)+L_3(i)-2b, &&-R_0(d)+2a'-L_0(i),\\
 &R_3(i)+L_3(d)-2f, &&2b'-R_0(i)-L_0(d).
\end{aligned}
$$
Each change vanishes by $D_i-D_d=2\lambda_i$. The remaining border
dependence uses only
$$
\begin{gathered}
 c+f,\ b+f,\ a+b,\ a+c,\ c'+f',\ b'+f',\ a'+b',\ a'+c',\\
 b-a',\ a'-c,\ b'-f,\ c'-f,\ 2(b'+b),\ c'-a,\ c-f',\\
 a-b',\ f'-b,\ a'+a,\ f'+f .
\end{gathered}
$$
Each is invariant by the two sign patterns. The center depends on the
margins only through $R_b(d)+L_b(d)$, also invariant. The corner, $g$
and all fixed scalar factors are unchanged by the potential. This proves
factorwise equality to the conjugated lift in all three slots, so the
resulting trace identity evaluates the original matrix product.

## Counting the actual maps

The [gate generator](shear_potential.py) works directly with the boxed
entries. Write $P=d(d-1)$ and let $\epsilon=1$ at the pin, $0$ at the
free origin. For example, to form $4K$, scale the sum of the $2b_i$
and $2h_i$ by $1/t$. The left slot carries the weight $-t$ on the two
off-diagonal borders, so its doubled path sums are just signed copies of
the unscaled sums. Undo the weight once per aggregate where necessary.
Use the [border reuse](path-sums.md) in both versions. Start the row sum
of $B$ and the column sum of $E$ at label $i$ with their diagonal and
the term at $i+2\bmod d$. Each first addition then supplies a required
ordinary output.

Let $T_3=16\binom{d+1}{3}$. A forward map uses the following numbers
of signed additions and fixed nonunit scales. The right and test maps
have identical bills. The last row of additions is one larger in those
slots, indicated by $j=1$ there and $j=0$ on the left.

| Stage | Additions | Scales on left | Scales on right or test |
|---|---:|---:|---:|
| Ordinary entries and path forms | $8P+2d-2+\epsilon(d+5)$ | $2+2\epsilon$ | $2+2\epsilon$ |
| Path sums and borders | $4d^2+d+3+\epsilon$ | $3d+3$ | $4d+1$ |
| Margins | $4d^2-2d+2+4\epsilon$ | $4$ | $4d+2$ |
| Triangles | $2T_3-2P$ | $4P$ | $0$ |
| Ordinary outputs | $7P-2d+\epsilon(P-4)$ | $2P$ | $2P$ |
| Boundary and center | $34d+19+j+\epsilon(2d+11)$ | $19d+18+\epsilon(4-[d=5])$ | $6d+12+\epsilon$ |

In each closing triangle one can place the directed edge $(i,d)$ in
the block-2 position of either mixed family. Each choice of the other
ordinary label gives one such sum per family. Folding the zero input
removes exactly $2P$ additions per slot. In the boundary the three
sums $a+b$, $a'+c'$ and $b'+f'$ are the already available doubled path
sums. Fold zero operands and reuse the numerator for $-3g$, including
the left weight when $d=5$. The gate list retains all other charges.

Sum over the three slots and add rank minus $(2d)^2$ to transpose the
test map. Relative to the corresponding [two-depth base](path-depth.md),
before any extra binary expansion, the reduction is
$$
 6d^2+25d+14-4\epsilon+\epsilon[d=5].
$$
At side 32 the pinned map goes from 101,726 to **99,780** linear
operations for 14,180 products. The free map goes from 100,809 to
**98,859** for 14,186 products. The former unmodified
[179-step control](double-lift.md#what-is-compared) charges 104,810
linear operations on its pinned map. All three comparisons include
the respective transpose correction. The [partial path construction](selected-pairs.md)
uses the saved linear work to lower both counts at larger orders.
