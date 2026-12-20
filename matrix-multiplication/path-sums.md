# Starting two border sums on ordinary paths

At a pinned base of order $n=2d$, the [circuit](path_sums.py) saves
**$6d$ additions and two fixed scales** over the
[pinned closing circuit](pinned-boundary.md). Each signed output form,
its position and the product count stay unchanged. At order 32 the
additional saving is 98 real operations per scalar address. The combined
linear bill including transposition becomes **101,628** at 14,180 products.

## Two reusable first additions

In the [ordinary paths](path-sharing.md), write $B_{ij}=a_{ij}+b'_{ij}$
and $E_{ij}=b'_{ij}+f_{ij}$. Both diagonal entries equal $u_i$.
In each of the three forward slots the [border](shared-lift.md)
uses the sums
$$
 S_i=\sum_j B_{ij},\qquad T_i=\sum_j E_{ji}
$$
before scaling. For $i=0,\ldots,d-1$ choose $k=(i+2)\bmod d$.
Since $d\ge5$, $k\ne i$ and $\{i,k\}\ne\{0,1\}$. Begin $S_i$
with $B_{ik}+u_i$ and $T_i$ with $E_{ki}+u_i$. Sum the other
$d-2$ terms in their original order. The charge of each full sum
remains $d-1$ additions.

The two sheared middle factors of the ordinary path at $(i,j)$ are
$$
 X'_{ij}=E_{ji}+u_i,\qquad Z'_{ij}=B_{ji}+u_j .
$$
Thus the new first additions are exactly $Z'_{ki}$ and $X'_{ik}$.
They occur before the corresponding path gates, and neither path is
the exception $(0,1)$. The three cyclic rotations place each factor in
every slot once. Reuse the two signed wires in that slot. This removes
$2d$ gates from each of the three forward maps.

## Two copies of the numerator

The [pin](fixed-origin.md) supplies $g=N/3$. On the right and in the
test map, the closing formula uses the unweighted origin $G=g$.
The bias $\ell-3G$ can therefore take its second operand directly
from $-N$. This removes one nonunit scaling per unweighted slot. On
the left $G=-(d-2)g$, so its scale remains charged. The same rule
works when $N$ is supplied as an independent formal input.

## Counts and verification

Relative to the control of the pinned shear, the three successive
reductions sum to
$$
 (6d^2+86d-32)+(12d+12)+(6d+2)=6d^2+104d-18.
$$
All changes precede the decoder transpose. Its dimension correction
is unchanged, as are the repeated directions and signs used by the
path schedule. Appending $j$ transported binary axes multiplies the
incremental saving by $4^j$. For example, at order $3584=32\cdot16\cdot7$
the two-coordinate complex schedule saves another
$2\cdot98\cdot112^2=2{,}458{,}624$ operations before reoptimization.
This saving comes from the real maps in both coordinates. It leaves the
Cartesian conversion charge unchanged.

Run the offline checks with

~~~sh
python3 -B -S path_sums.py 10 12 16 32
~~~

The verifier reconstructs the pinned and independent-numerator tapes.
It checks the signed operand lists, the absence of other readers of any
changed partial sum, and the exact operands of each displaced path gate.
It checks the two reciprocal scales directly. Every unmodified gate is
copied with its references remapped. Thus induction in the original
gate order gives equality for all outputs, including their supports,
without storing expanded coefficient arrays. The verifier also checks
the rank and every selected signed path identity, and compares dense
integer output forms and the full transposed product through side 16.
