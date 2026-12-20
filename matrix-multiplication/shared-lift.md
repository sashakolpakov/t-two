# Recovering the lift from the ordinary paths

At base order $n=2d$, the [shared lift](shared_lift.py) saves $78d+10$
linear operations over the [zero section](zero-section.md). It gives the
same signed output in every slot of every term. The saving at base 32 is
1,258 operations per scalar position, or 80,512 for one real step on
order 256 with child side 8. This is an exact arithmetic count. The
product count and all the existing ordinary path rebates stay unchanged.

## Reorder the construction

Write $t=d-2$. Use the signed blocks $X_b$ and adjusted blocks $Y_b$
of the [zero section](zero_section.py), with $g=0$. For $i<d$ set
$$
 \rho_i=X_0(i,i)+X_2(i,i),\qquad c_i=X_2(i,i),\qquad e_i=X_3(i,i).
$$
Let $s=\sum_i\rho_i$, $U=\sum_i c_i$, $V=\sum_i e_i$, $r=s/t$ and
$q=(U+V)/t$. Ordinary entries satisfy
$$
 Y(i,j)=X(i,j)+(-\rho_i+c_j,\rho_i+e_j,-c_j,-e_j).
$$
These entries can therefore be made before any closing entry.
Build the four [path forms](path_shear.py) immediately,
$$
 A=Y_0+Y_2,\quad B=Y_0+Y_1,\quad C=Y_2+Y_3,\quad E=Y_1+Y_3 .
$$
Their diagonal is $(0,u_i,0,u_i)$ with $u_i=Y_1(i,i)$. Store the same
off-diagonal wires for later use in the paths. Write
$$
 (a_i,b_i,h_i,p_i)=\frac1{2t}
 \left(\sum_j A(j,i),\ \sum_j B(i,j),\ \sum_j C(i,j),\ \sum_j E(j,i)\right).
$$
The adjusted entries give
$$
 (a_i,b_i,h_i,p_i)
 =\big(X_0(d,i)-r/2,\ X_0(i,d)+q/2,\
       X_3(i,d)-q/2,\ X_3(d,i)+r/2\big).
$$
The $X$ entries on the right are the original augmented columns and rows,
each a sum over two blocks divided by $2t$. For example $A(j,i)$ subtracts
$\rho_j$ and $B(i,j)$ adds $c_j+e_j$. The other two signs follow from
the same formulas. In particular the common corner $K=X_b(d,d)$ satisfies
$2K=(\sum_i b_i+\sum_i h_i)/t$.

## The potential which identifies two border entries

The old closing adjustments are $e_d=-K-r$ and $c_d=q-e_d$.
In every slot choose the additive potential
$$
 \lambda_i=0\ (i<d),\qquad
 \lambda_d=(c_d-e_d)/2,\qquad
 \delta=\lambda_d-r/2=(2K+q+r)/2 .
$$
Change $Y_b(i,j)$ by $\sigma_b(\lambda_i-\lambda_j)$ with
$\sigma=(1,-1,-1,1)$. In these coordinates the two borders are
$$
\begin{aligned}
 Y'(i,d)&=(b_i-\rho_i,\ b_i+\rho_i,\ h_i,\ h_i),\\
 Y'(d,i)&=(a_i+m_i,\ p_i+v_i,\ a_i-m_i,\ p_i-v_i),\\
 m_i&=c_i+\delta,\qquad v_i=e_i-\delta,\\
 Y'(d,d)&=(2K+q,\ 0,\ -q-r,\ 2K+r).
\end{aligned}
$$
In particular $Y'_2(i,d)=Y'_3(i,d)$ as actual wires. Compute the
ordinary row and column margins of blocks 0 and 3 directly on $Y'$,
omitting the zero diagonal and appending the border with weight $-t$.
Write $R_b$ and $L_b$ for the closing row and column margins. With
$W_b=-tY'_b(d,d)$, use
$$
\begin{aligned}
 L_0&=\sum_i b_i-s+W_0,& L_3&=\sum_i h_i+W_3,\\
 R_3&=\sum_i Y'_3(d,i)+W_3,& R_0&=U-V+4\delta-R_3 .
\end{aligned}
$$
Indeed $\sum_i(a_i+p_i)=2tK$, $\sum_i(m_i-v_i)=U-V+2d\delta$ and
$W_0+W_3=-2t(K+\delta)$. This proves the last equality using $d-t=2$.

For completeness the potential leaves each factor unchanged. In a pure
triangle the changes telescope. In a mixed triangle the three coefficients
of the potential differences have equal sign, so they telescope as well.
The ordinary rows change by $t\lambda_d$ and the ordinary columns by
$-t\lambda_d$. The closing changes are $d\lambda_d$ and $-d\lambda_d$.
This preserves every ordinary path and every center term. In the
[boundary](preweighted_boundary.py) the four changes of the margin
expressions, divided formally by the common border weight times
$\lambda_d$, have coefficients
$$
 d-t-2,\quad -d+2+t,\quad t-d+2,\quad -2-t+d .
$$
All vanish. For the remaining expressions use the signs $(-,+,+,-)$
on $Y'(i,d)$ and their negatives on $Y'(d,i)$. Each surviving border
sum or difference has zero change, including the paired terms
$2Y'_1(d,i)+2Y'_1(i,d)$ in the common tail. This verifies the change
from the unshifted lift. The previous [left potential](corner_gauge.py)
also preserved the same factors.

## Accounting

The left slot uses weight $-t$ for all off-diagonal borders. Store
$-t(a_i,b_i,h_i,p_i)$ directly by scaling each path sum by $-1/2$.
The sums of the two paired border entries in each of the four directions
are then the negatives of the original path sums. Reuse all four in
the boundary. For every slot the identity $Y'_2(i,d)=Y'_3(i,d)$ lets
the sum of these two entries supply the doubled third-block entry as
well. The three closing aggregates needed without the left weight are
individually rescaled after summation.

The following savings charge each addition, subtraction and nonunit
scale once. The first line includes the four moved ordinary path
forms in both accounts. The remaining ordinary gates, triangle additions,
center gates and transpose dimension correction agree.

| Work saved | Left additions | Left scales | Right or test additions | Right or test scales |
|---|---:|---:|---:|---:|
| Lift, entries, margins and path forms | $19d+3$ | $5d-1$ | $19d+2$ | $3d+2$ |
| Triangle scales | 0 | $3d$ | 0 | 0 |
| Boundary | $4d$ | $d$ | 0 | $d$ |
| Total | $23d+3$ | $9d-1$ | $19d+2$ | $4d+2$ |

For the first line the new three stages use respectively
$10d^2-4d-2$, $4d^2+4d+3$ and $4d^2-3d+6$ additions. The scale counts
are $(2,7d+4,4)$ on the left and $(2,4d+2,4d+3)$ on the right and test.
The old counts including the four path forms are $18d^2+16d+10$
additions and $12d+9$ scales on the left, $18d^2+16d+9$ additions and
$11d+9$ scales in each other slot. The new triangle scale count on the
left is $4d(d-1)$, down from $4d^2-d$.

## Verification

Run the standard-library checker from this directory.

~~~sh
python3 -B -S shared_lift.py
~~~

For every even base from 10 to 64 it checks the actual gate counts,
ordinary path wire identities and equality with the zero-section factors
by exact rational coefficients. Simultaneous permutations of ordinary
labels act on both sets of formulas. An input coordinate therefore needs
only diagonal $(0,0)$ and off-diagonal $(0,1)$ in each of four blocks.
Fix labels 0 and 1 and the closing label. In an output group with
$k$ other ordinary labels, permute them onto $2,\ldots,k+1$. The checker
keeps every output of each resulting group, including both triangle
orientations, so any reordering induced inside the group is included.
This gives 7,488 coefficient comparisons per base over the three slots.
At 10, 12, 16 and 32 it additionally compares every signed forward output
on dense data and checks the transposed matrix product against the direct
sum. The programs use packed gate storage and process one slot at a time.
