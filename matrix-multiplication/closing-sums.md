# Four closing margins from two lifted totals

At LITA base order $n=2D$, the [new preparation circuit](closing_sums.py) saves
$9D-24$ linear operations per scalar position relative to the
[corner potential](corner_gauge.py). This is **120 operations at base 32**.
Every rank-one factor and every shared path stays the same. The identities
hold for an arbitrary value of the common origin $g$, including zero.
They use only the lift and its margins. The argument for these maps therefore
applies before deciding which ordinary edge terms are needed at a given origin.

## The two ways of summing the lift

Use the signed entries $X_{b,i,j}$, block number $b=0,1,2,3$, of the
[LITA lift](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/scripts/lita.py).
Set $t=D-2$. Indices below $D$ are ordinary. Let $K$ be the common signed
entry at $(D,D)$, equal to the total of the ordinary signed entries in all
four blocks divided by $4t^2$. Define
$$
 S_b=\sum_{i<D}X_{b,i,D},\qquad P_b=\sum_{i<D}X_{b,D,i},\qquad b=0,3 .
$$
Each augmented row entry $X_{b,i,D}$ sums an ordinary block row over the
two block columns and divides by $2t$. The column version uses the two
block rows. Hence
$$
 S_0+S_3=P_0+P_3=2tK .
$$
The [existing lift](weighted_lita.py) uses $2D-1$ additions for the
numerator of $K$, summing $2D$ row entries. Accumulate the two halves
separately and add them. This retains $S_0,S_3$ at the same cost and
leaves the four gates defining $g$ at their original positions.

Write $c_i,e_i$ for the two column adjustments and $\rho_i$ for the row
adjustment in that lift. Denote their closing entries by $C=c_D$, $B=e_D$
and $\rho=\rho_D$. Put $U=\sum_{i<D}c_i$ and $Q=C+B$. The lift gives
$\sum_{i<D}e_i=tQ-U$ and $\sum_{i<D}\rho_i=t\rho$. Both $U$ and $Q$ are
already available. The adjusted entries in the blocks of interest are
$$
 Y_{0,i,j}=X_{0,i,j}-\rho_i+c_j,\qquad
 Y_{3,i,j}=X_{3,i,j}-e_j.
$$
Let $R_b$ be the row sum of $Y_{b,D,j}$ and $L_b$ the column sum of
$Y_{b,i,D}$, with weight $1$ for an ordinary index and $-t$ for $D$.
The total index weight is two. Substitution gives
$$
 \begin{aligned}
 R_0&=P_0-tK+U-tC-2\rho,& R_3&=P_3-tK+U-tC,\\
 L_0&=S_0-tK+2C,& L_3&=S_3-tK-2B .
 \end{aligned}
$$

## The right and test maps

Keep the direct calculation of $R_3$. The ordinary margin circuit
contains $U-tC$ before subtracting $2g$. Thus the other three margins are
$$
 R_0=2((U-tC)-\rho)-R_3,\qquad
 L_0=H+2C,\qquad L_3=-H-2B,\qquad H=S_0-tK .
$$
This uses three operations for $R_0$ and six for both columns. The
previous four sums used $4D$ additions, with the two corner scales
$-tY_{b,D,D}$ supplied separately. Now only $R_3$ needs such a scale.
The saving is $(4D+2)-(D+9+1)=3D-8$ in each slot.

## The left map

With the [corner gauge](double-lift.md), the closing row offsets are
$DC-t\rho$ in block zero and $DC$ in block three. The column offsets
are their negatives. In the new coordinates keep $R'_3$ directly, and
use the two already weighted corners $W_b=-tY_{b,D,D}$ to form
$$
 \begin{aligned}
 L'_0&=S_0+W_0,\\
 L'_3&=S_3-DQ+W_3,\\
 R'_0&=2U+4C-D\rho-R'_3 .
 \end{aligned}
$$
For example $W_0=-t(K-\rho+C)$, giving the first formula immediately.
The third follows by adding the two row offsets to $R_0+R_3$ and using
$D-t=2$. Both weighted corners are required elsewhere in this slot.
Excluding them from both prices, the four previous sums and two corrections
cost $4D+2$. The new bill is $D+1+3+6$, saving $3D-8$ again.

All three slots together trade $9D-14$ additions for ten additional
nonunit scales. The test transpose has the same dimension correction.
With $j$ transported binary levels, child side $v$ and real width $w$, a
full standalone base saves $(9D-24)4^jwv^2$ operations at equal linear
prices. For an isolated order-256 real step with base 32, $j=0$ and $v=8$,
the saving is 7,680 operations. The count here concerns linear work.
It gives neither a rank reduction nor a timing estimate.

## Verification

Run the following with standard-library Python from the matrix multiplication
directory.

~~~sh
python3 -B -S closing_sums.py
~~~

For all 28 bases the checker propagates an independent unit seed backward
from each of the four closing margins in each slot and compares the exact
coefficients on all original $n^2$ inputs with the prior circuit. It also
checks the four origin gates, individual operation counts and dense prefix
values. At orders 10, 12, 14 and 16 it compares the complete forward maps,
transposes the test map and compares the dense product against direct
multiplication. To select the new preparation use
`corner_gauge.axis(n, slot, tape, prepare=closing_sums.margins)`. The
existing choice of the ordinary-edge list can be passed independently.
