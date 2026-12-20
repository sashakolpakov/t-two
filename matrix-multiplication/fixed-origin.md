# Keeping the original product count under a common shear

For the order $b=2d$ [LITA base](weighted-cover.md) with $5\le d\le32$,
the [pinned circuit](fixed_origin.py) saves
$$
 \Delta_b = 6d^2+86d-32
$$
linear operations relative to the [179-step control](double-lift.md#what-is-compared).
It keeps the rank, the term order and all the shared paths. At order 32
this reduces the map charge from 104,810 to 101,930 at **14,180 products**.
No specialization of the input matrices is required.

## Pinning after the change of coordinates

In all three trace slots use the same [block shear](edge-shift.md)
$M\mapsto HMH^{-1}$. The trace pairing cancels the three basis changes.
Write $x_b$ for the four physical signed blocks, $X_b$ for the corresponding
signed conjugated blocks and $Y_b$ for the adjusted blocks. All operations
below use the physical entries directly.

On ordinary labels put
$$
 \rho_i=x_0(i,i),\quad c_i=x_2(i,i)+g,\quad
 e_i=x_3(i,i)-c_i,\quad u_i=x_1(i,i).
$$
For $i\ne j$, suppress the subscripts $ij$ on the right as needed. Eight additions give
$$
\begin{aligned}
 A&=x_0(i,j)-\rho_i, & C&=x_3(i,j)-x_3(j,j),\\
 B&=x_1(i,j)-C, & E&=x_1(i,j)-A,\\
 c&=x_2(i,j)-c_j, & a&=A-c,\qquad b'=B-a,\qquad f=C-c.
\end{aligned}
$$
Here $(a,b',c,f)=Y(i,j)$, so $A=a+c$, $C=c+f$, $B=a+b'$ and $E=b'+f$.
Only the second line of entry computations involving $c$ and its descendants
depends on the origin. The four path forms on the diagonal are $(0,u_i,0,u_i)$.

The pin is particularly simple. Let $\bar c_{ij}=x_2(i,j)-x_2(j,j)$ and put
$$
 N=B_{01}-A_{01}+\bar c_{01}+\bar c_{10},\qquad g=N/3.
$$
Since $b'_{ij}=B_{ij}-A_{ij}+\bar c_{ij}-g$ and $c_{ji}=\bar c_{ji}-g$,
the middle factor $\pi_{01}=b'_{01}+c_{10}-g=N-3g$ vanishes.
This is precisely the original pin on the conjugated matrix by the
[ordinary path identity](zero-section.md#the-missing-six-terms).
Delete the two middle terms at this directed pair and their rotations.
This removes six products. The other $3(d(d-1)-1)$ paths keep their three
repeated signed factors. In the implementation the exceptional $A,B,C$
are reused. No full zero-origin circuit is evaluated.

## The boundary and the shift of the margins

Use $t=d-2$, $s=\sum\rho_i$, $U=\sum c_i$, $V=\sum e_i$,
$r=s/t$ and $q=(U+V)/t$. The [four path sums](shared-lift.md)
$(a_i,b_i,h_i,p_i)$ and corner $K$ are unchanged, since the four path forms
are origin independent. In the original lift the last adjustments satisfy
$$
 e_d=-g-K-r,\qquad c_d=q-e_d.
$$
Use the potential $\lambda_d=(c_d-e_d)/2$, $\lambda_i=0$ for $i<d$.
Each block receives $\sigma_b(\lambda_i-\lambda_j)$ with
$\sigma=(1,-1,-1,1)$. The [cancellation proof](shared-lift.md#the-potential-which-identifies-two-border-entries)
uses differences alone, so it holds also at this pin. Now
$$
 \delta=\lambda_d-r/2=(2K+q+r+2g)/2,\quad
 m_i=c_i+\delta,\quad v_i=e_i-\delta.
$$
Substitution gives the actual border
$$
\begin{aligned}
 Y'(i,d)&=(b_i-\rho_i,b_i+\rho_i,h_i,h_i),\\
 Y'(d,i)&=(a_i+m_i,p_i+v_i,a_i-m_i,p_i-v_i),\\
 Y'(d,d)&=(2K+q+g,-g,-q-r-g,2K+r+g).
\end{aligned}
$$

For blocks 0 and 3 add $g$ to **all** row margins and subtract $g$
from **all** column margins. These changes cancel in every row-column
pair in the ordinary, boundary and center formulas. Ordinary rows then use
their usual subtraction of $2g$. Both ordinary sums can now omit the diagonal
entry $g$. Put $W_b=-tY'_b(d,d)$. The closing columns and rows in this gauge are
$$
\begin{aligned}
 L_0&=\sum b_i-s+W_0-g,& L_3&=\sum h_i+W_3-g,\\
 R_3&=\sum Y'_3(d,i)+W_3+g,&
 R_0&=U-V+4\delta+2g-R_3 .
\end{aligned}
$$
Indeed $\sum(a_i+p_i)=2tK$, $\sum(m_i-v_i)=U-V+2d\delta$ and
$W_0+W_3=-2t(K+\delta)$. The remaining formulas are the
[weighted boundary and center](preweighted_boundary.py).

## Exact count and checks

Write $T=16\binom{d+1}{3}$, $P=d(d-1)$. Each entry in this table
counts gates in one forward map. The middle column applies to all slots
except where two values are given in left, other order.

| Stage | Additions | Left scales | Right or test scales |
|---|---:|---:|---:|
| Ordinary inputs | $8d^2-3d+3$ | 4 | 4 |
| Border | $4d^2+4d+5$ | $7d+4$ | $4d+2$ |
| Margins | $4d^2-3d+10$ | 4 | $4d+3$ |
| Triangles | $2T$ | $4P$ | 0 |
| Ordinary paths | $8P-4$ | $2P$ | $2P$ |
| Boundary | $43d+11$ | $19d+10$ | $6d+5$ |
| Center | 19 or 20 | 12 | 9 |

Add the three forward counts and the test transpose adjustment
$\operatorname{rank}-b^2$. Subtraction from the control gives $\Delta_b$.
Appending $j$ transported binary levels multiplies the saving by $4^j$,
since only the base maps changed. All path rebates still apply.

Run the standard-library checker in this directory.

~~~sh
python3 -B -S fixed_origin.py
~~~

For the coefficient check alone, replace $N$ in both maps by an independent
input and restore all six terms. This recovers ordinary-label symmetry.
The [representatives](shared-lift.md#verification) need eight physical
input columns and one new column for the independent numerator. The checker
uses 8,424 rational coefficient comparisons per base. It also verifies the
actual pinned gate counts, path equalities and product counts for all 28 bases.
At bases 10, 12, 16 and 32 it compares all signed factors on dense integer
data with the control on explicitly conjugated inputs and checks the whole
product via the test transpose.
