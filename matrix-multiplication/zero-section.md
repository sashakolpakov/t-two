# Free choice of origin and a smaller complex product

For the [179-step control](double-lift.md#what-is-compared), give every real addition, subtraction, variable product and fixed nonunit scale price one. Signs and copies are free. Charge Cartesian input and output, the linear maps, padding and assembly. Let $B(n)$ be the minimum control price and $U(n)$ the cost of the cheapest available construction described below, including the [previous grids and exchange](double-lift.md). Then

| Field | Orders | Lower bound on $(B-U)/B$ |
|---|---:|---:|
| Real | every $n\ge228$ | 0.0062% |
| Complex | every $n\ge12$ | 0.0034% |
| Real | $228\le n\le1024$ | 0.0816% |
| Complex | $12\le n\le1024$ | 0.0338% |

There is no upper cutoff in the first two rows. The circuits compared here tie at real orders 128 and 227 and complex order 11. The later [combined proof](finite-prices.md) breaks both real ties and extends the real range down to 46. A tie says nothing about optimality outside the comparison.

Two distinct changes give the small-order result. At base 32 six extra scalar products make the choice of origin free, allowing many additions to be removed. At smaller complex orders it helps to place the change from two Cartesian coordinates to three real products **inside** a matrix tensor factor. The table separates these effects. Each entry is a complete price for one dense matrix product. A dash means the extra placement was outside the range checked or inapplicable.

| Field and order | Control | Reuse closing sums | Also free the origin | Also move Cartesian conversion |
|---|---:|---:|---:|---:|
| Real 128 | 2,903,232 | 2,903,232 | 2,903,232 | — |
| Real 256 | 20,320,640 | 20,312,960 | 20,254,464 | — |
| Real 512 | 132,794,816 | 132,764,096 | 132,550,272 | — |
| Real 1,024 | 891,175,232 | 891,052,352 | 890,338,176 | — |
| Complex 13 | 13,520 | 13,520 | 13,520 | 13,466 |
| Complex 128 | 8,791,616 | 8,791,616 | 8,791,616 | 8,742,464 |
| Complex 256 | 58,336,320 | 58,320,960 | 58,210,688 | — |
| Complex 512 | 387,685,440 | 387,624,000 | 387,243,392 | — |
| Complex 1,024 | 2,629,943,232 | 2,629,697,472 | 2,628,598,400 | — |

## The missing six terms

Let the base side be $b=2d$ and use the [signed lift](weighted_lita.py) of the [pinned LITA construction](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/scripts/lita.py). For a matrix $M$ set
$$
 X_{2a+c}(i,j)=(-1)^c M_{ad+i,cd+j},\qquad a,c\in\{0,1\},\quad 0\le i,j<d.
$$
Append label $d$ of weight $-(d-2)$ as in the [margin formulas](transported.md#reuse-the-original-margins). For distinct ordinary labels define
$$
 3L_{ij}=X_0(i,i)+X_1(i,j)+X_2(j,i)+X_3(j,j).
$$
The usual origin in each slot is $g=L_{01}(M)$. On ordinary labels let
$\rho_i=X_0(i,i)+X_2(i,i)$, $C_i=X_2(i,i)+g$, $E_i=X_3(i,i)-g$. The adjusted blocks are
$$
 Y(i,j)=X(i,j)+(-\rho_i+C_j,\rho_i+E_j,-C_j,-E_j).
$$
Consequently the middle wire of a [four-term path](path-sharing.md#a-path-and-a-change-of-its-paired-bases) is
$$
 \pi_{ij}=Y_1(i,j)+Y_2(j,i)-g=3(L_{ij}-g).
$$
At the usual origin the two middle triples of direction $(0,1)$ and both of their cyclic rotations vanish. **Restore all six triples before changing the origin.** Use the same two-column shear on every directed edge. The shear is a tensor identity for any $g$.

## Why the origin is free

For each input the possible origins form an affine line with the additive action $g\mapsto g+t$. We claim that the complete three-slot tensor is constant on each such line, even when the three origins vary independently.

Work over $\mathbb R$ or $\mathbb C$. Put $V=M_{2d}\oplus\mathbb F$ and treat $g$ as the last coordinate of $V$. Let $D\in (V^*)^{\otimes3}$ be the complete formula minus $\operatorname{tr}(ABC)$, with the test input in trace order. Every lift and every forward factor is linear on $V$. The pinned multiplication identity gives
$$
 D|_{H_{01}\times H_{01}\times H_{01}}=0,\qquad
 H_{ij}=\ker(g-L_{ij}).
$$
Simultaneous permutation of the ordinary labels in both halves and all slots preserves the trace and permutes the complete sum. The lift fixes the appended label, the pure triangles include both orientations up to cyclic order, the mixed triangles include all permutations, and the completed edges include every ordered pair. The boundary and center have no distinguished ordinary label. Thus the same restriction vanishes for every $H_{ij}$.

Choose four distinct ordered pairs. Their normals $g-L_{ij}$ are linearly independent because each has a private coordinate $X_1(i,j)$. Extend them to a basis of $V^*$. For any one of these normals the restriction to its hyperplane kills precisely the basis tensors having that normal in at least one slot. The other restrictions form a basis on the hyperplane. Hence every nonzero coefficient of $D$ would have to contain **all four** specified normals in only three slots. This proves $D=0$.

This argument transfers the pinned identity to arbitrary origins. The independent coefficient check below also verifies the particular section $g=0$ directly for each base used here.

## The exact cost of the zero section

First apply the [closing-sum identities](closing-sums.md), which save $9d-24$ linear operations without changing the terms. Compare the pinned and zero sections after this common change. Set $g=0$, propagate zero operands, and do no general circuit simplification. The following numbers are decreases in forward map cost.

| Stage | Left | Right | Test |
|---|---:|---:|---:|
| Lift | $2d+5$ | $2d+5$ | $2d+5$ |
| Adjusted entries and triangles | 0 | 0 | 0 |
| Margins | 2 | 2 | 2 |
| Ordinary edges | $d^2-4$ | $d^2-4$ | $d^2-4$ |
| Boundary | $2d+11$ | $2d+10$ | $2d+10$ |
| Center | 4 | 3 | 3 |

For example, the lift loses the four gates that compute $g$, the $2d$ ordinary adjustments by $g$ and one closing adjustment. Ordinary edges lose the $d$ diagonal offsets and $d(d-1)$ subtractions in the completed formula, after paying four gates for the restored direction. The total forward saving is $3d^2+12d+50$. Transposing the test adds the number of terms minus $b^2$ to its forward bill, so the six extra terms reduce the net linear saving to
$$
 S(d)=3d^2+12d+44.
$$
The base changes from $r$ terms and $e=3(d(d-1)-1)$ paths to $r+6$ terms and $e+3$ paths. At side 32 the successive (products, linear operations) counts are $(14180,104810)$, $(14180,104690)$ and $(14186,103686)$.

### Example at real order 1,024

Take a base of side $b=32$ with $r$ products, $a$ linear operations and $e$ paths. With $j$ transported binary levels put $q=7^j$, $h=4^j$. The [shared path rule](path-sharing.md#the-cost-of-one-path) gives a linear charge per child position of
$$
 a'=ha+4r(q-h)+3j(2^jb)^2/4-e(4q-3h).
$$
The second term expands the internal binary maps, the third pays for the external changes, and the last removes repeated wires. Before the last subtraction the zero section changes the price by $-hS(d)+24(q-h)$ relative to the shorter pinned maps.

For $j=2$ the children have side 8, cost $C=960$ and $R=512$ products. The total and product count are respectively
$$
 64a'+q\big[(r-4e)C+e(3C+2R)\big],\qquad qrR.
$$
The three values of $a'$ are 3,467,180, 3,465,260 and 3,449,544. The total falls by **837,056**, while products increase from 355,747,840 to 355,898,368. Thus 987,584 fewer linear operations pay for 150,528 extra products. These circuits are selected at equal prices. Changing the price requires another optimization.

## Moving the complex split through the tensor

For the product of $a+ib$ and $c+id$ set $P=ac$, $Q=bd$, $R=(a+b)(c+d)$. Return $(P-Q,R-P-Q)$. The forward output test $(x,y)$ becomes $(x-y,-x-y,y)$. The two input maps cost one addition each and the decoder costs three. Real-linear maps acting on matrix indices commute with the forward slot maps acting on these two coordinates. This is an identity between tensor products of linear maps. Apply it before transposing the test slot.

Let $F(k)$ denote the new real core price. For $j$ [binary levels](transported.md#give-both-sides-the-order-two-changes) take $k=\lceil n/2^j\rceil$ and $s=2^jk$. The external maps have the same input and output dimension. Their charge is $E=3js^2/4$. The remaining binary charge is $I=4(7^j-4^j)k^2$ including the test transpose. Apply the external maps on the two real coordinates before splitting into three. The bill becomes
$$
 2E+5s^2+3\big(I+7^jF(k)\big).
$$
For the same padded side the old placement paid $3E$ instead of $2E$. At $n=128$, $j=4$, this saves 49,152 additions with 3,687,936 variable products on both sides.

The [Hopcroft–Kerr maps](hk_maps.py) give a second option. Put $x=\lceil n/3\rceil$, $y=\lceil n/2\rceil$, $h=\lceil n/6\rceil$. Apply the rectangular maps to the two components and split each of the 15 rectangular products into three real ones. The charge is
$$
 2(22xy+21x^2)+15\big[2xy+3x^2+3(F(x)+4F(h)+x^2)\big].
$$
Indeed $0\le y-x\le h$, $x\le2h$, so the remainder after an $x$-square contraction fits four $h$-square products and one $x^2$ merge. The rectangular option gives strict savings at 42 and 54.

### Transport the three faces of an odd order

Write $n=2k+r$, $s=2k$. Take $r=1$ for an odd side. Partition the three index sets into sizes $k,k,r$. On their leading squares use
$$
 A=\begin{pmatrix}a&b\\c&d\end{pmatrix},\quad
 B=\begin{pmatrix}e&f\\g&h\end{pmatrix},\quad
 Z=\begin{pmatrix}x&y\\z&w\end{pmatrix}.
$$
Here $Z$ pairs entrywise with the output. The external maps replace $c,f,w$ by $S=c+d$, $T=f-e$, $W=y+w$ respectively. Changing only the leading cube and ignoring how the other products use these entries would undercount. The following corrections work in each real contraction.

* For an exterior column $\binom{U}{V}$ of $B$, compute the bottom half as $SU+d(V-U)$. This costs $kr$ extra subtractions.
* For an exterior row $(U,V)$ of $A$, compute $J=Ue$ once. The two outputs are $J+Vg$ and $UT+Vh+J$. The first can start its sum with $J$. Adding $J$ to the second costs $kr$.
* For the contraction through the exterior middle index, the update is $\binom{U_1}{U_2}(V_1,V_2)$. Its contributions in test coordinates $(x,y,z,W)$ are $U_1V_1,(U_1-U_2)V_2,U_2V_1,U_2V_2$. Forming the difference costs $kr$.

Terms involving two or three exterior labels only read unchanged entries. Thus three corrections of size $kr$ suffice. The three real contractions together pay $9kr$. For $D(m)=(2m-1)m^2$ the resulting price with classical children is
$$
\begin{aligned}
 &6k^2+5n^2+3\big[D(n)-D(s)+3kr+12k^2+7D(k)\big]\\
 &\qquad=(6n+2)n^2-3(2k-11)k^2+9kr .
\end{aligned}
$$
The difference $D(n)-D(s)$ includes the merges into the existing leading outputs. At $n=13$ the correction costs 54 and leaves a saving of 54. The [coefficient check](cartesian_transfer.py) expands all $9^3$ entries of this block tensor. The argument extends to blocks because all products keep the input order and all row, inner and column sizes match.

## Verification and coverage

[The coefficient verifier](zero_section.py) builds a signed list of gates in each slot. It checks the four defining gates of the pinned origin before removing them, the complete list of paths with signs, and the linear gate bill. It checks **2,041,856 rational coefficients** over the 28 even bases from 10 to 64 using the following two symmetries.

1. Relabel ordinary labels simultaneously in all slots. For a coefficient of $X_{ij}Y_{kl}Z_{mr}$, put the first row label at zero, the first two labels among the first two, the next two among the first four, and all six among the first $\min(d,6)$. The half of each matrix index remains free. This suffices to check every coefficient against $\delta_{jk}\delta_{lm}\delta_{ri}$ in trace order.
2. Fix those first $m=\min(d,6)$ labels. On these restricted inputs the other ordinary vertices are interchangeable. The term groups are the 16 terms per unordered triangle including the closing vertex when present, 24 per ordinary unordered pair, 26 per boundary vertex, and 10 center terms. For a group using $\ell$ other labels take the first $\ell$ of them, weighted by $\binom{d-m}{\ell}$. An order-preserving identification of the chosen labels preserves the order in the group.

Clear a common denominator in each slot. For a fixed pair of input coordinates pack test coefficients as successive powers of a radix larger than the product of denominators plus the term count times the product of the three maximum absolute integer coefficients. Each coefficient of the signed difference has magnitude below the radix. Reduction modulo the radix and successive division prove that a zero packed integer implies every coefficient is zero. Five dense rational products provide a separate check of the decoder.

[The price verifier](origin_prices.py) computes the same [control](double-lift.md#what-is-compared) and two enlarged choices, reoptimizing at every size. The closing sums shorten the pinned steps. The zero section adds 140 alternatives, one for each base and transported depth. It retains the pinned choice. At path depth $i$ the objective for total $C$ and product count $R$ is $3^i C+2(4^i-3^i)R$. The checker expands the selected circuits and verifies this price and the exterior charge separately. Both sides minimize over the same [tiled border](grid_isolation.py) with leading side at least $7n/8$. The [saved rows](zero-section.tsv) sample a calculation over **all** orders through 4,096.

* For real orders 228 through 3,686 the smallest saving fraction occurs at 3,147 and equals $22848/367872259$.
* For complex orders 130 through 3,655 it occurs at 3,592 and equals $3010560/87783526951$.
* For complex orders 12 through 130 the [separate calculation](cartesian_transfer.py) adds binary depths one through five, the rectangular option and the corrected odd face formula. It reoptimizes the border. The smallest fraction is $441/250702$ at 85.
* For all remaining orders the [earlier proof](double-lift.md#beyond-the-finite-table) guarantees at least 0.01% against the same control from 3,687 real and 3,656 complex.

The bounds on the opening table follow by taking the better available construction at each order. The two small-order verifiers suffice for the finite bridge. The proof above gives exact operation counts and leaves device performance open.

~~~sh
python3 -B -S closing_sums.py
python3 -B -S zero_section.py
python3 -B -S origin_prices.py
python3 -B -S cartesian_transfer.py
~~~
