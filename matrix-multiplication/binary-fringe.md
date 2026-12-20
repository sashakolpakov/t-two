# Transporting a binary basis across an incomplete block

This comparison isolates incomplete blocks. The later [coupled circuit](mixed-binary.md) breaks the real order-128 tie. The [combined proof](finite-prices.md) includes both constructions.

**Of the 182 real orders through 227 tied by the previous menu, shared fringe corrections break 98 ties. Removing zero products from padded binary powers breaks another 23.** The 121 new wins include 61 odd orders. At order 152 the real cost drops by 225,234 operations, or 4.47%. At complex order 50 the saving against the same control exceeds 6%.

Use equal cost per real addition, subtraction, fixed nonunit scale and variable product. Signs and copies are free. Both sides start and end in Cartesian coordinates for complex matrices. The [control](path-sharing.md) uses the 179 square steps with shortened maps and the common corner change, full path optimization, rectangular and classical rules, both complex modes and the optimized tiled border. The previous menu adds [closing sums and the zero section](zero-section.md) and, for complex matrices, the [Cartesian options](cartesian_transfer.py). Here we test those options through 227. Both new choices also compete for core and tile prices. This is an exact operation comparison. Wall time, memory traffic and numerical accuracy are separate questions.

| Field | Order | Control | Previous menu | With both new options | Winning core |
|---|---:|---:|---:|---:|---|
| Real | 63 | 409,920 | 409,920 | 404,351 | Crop, depth 3 |
| Real | 77 | 740,196 | 740,196 | 715,260 | Faces on 76, tile 1 |
| Real | 127 | 2,903,232 | 2,903,232 | 2,891,647 | Crop, depth 4 |
| Real | 128 | 2,903,232 | 2,903,232 | 2,903,232 | Tie |
| Real | 137 | 3,746,852 | 3,746,852 | 3,613,708 | Faces on 136, tile 1 |
| Real | 152 | 5,036,311 | 5,036,311 | 4,811,077 | Faces |
| Real | 227 | 14,901,652 | 14,901,652 | 14,837,969 | Faces on 226, tile 1 |
| Complex | 50 | 669,956 | 664,772 | 629,441 | Faces |
| Complex | 101 | 4,934,381 | 4,912,306 | 4,683,607 | Faces on 100, tile 1 |
| Complex | 127 | 8,790,341 | 8,742,464 | 8,707,454 | Crop, depth 4 |

## Three inverse changes on the fringe

Write $t=s+h$ and $s=2^j k$. Use $j$ [binary tensor factors](transported.md) on the leading square, with a final coordinate in $[k]$ and a $j$-bit block label. Leave all other entries alone. An entry of the multiplication tensor has three labels, the row, middle and column. The leading cube uses only interior labels. Terms with two or three exterior labels use only unchanged entries. For exactly one exterior label, a single slot sees the leading square.

View each exterior vector as a column. If a changed interior vector is $Lu$, the contraction with the opposite fringe vector $v$ uses $(Lu)^T(L^{-T}v)$. In the following table each pair $(U,V)$ is indexed by one bit. $Z$ is the forward test on the output. These replacements follow directly from the three [one-level changes](zero-section.md#transport-the-three-faces-of-an-odd-order).

| Exterior label | Interior slot | Activating bit | Opposite fringe pair | Correction |
|---|---|---|---|---|
| Column | $A$ | row bit 1 | $B$ along the middle | $(U,V-U)$ |
| Row | $B$ | middle bit 0 | $Z$ along the column | $(U+V,V)$ |
| Middle | $Z$ | column bit 1 | $A$ along the row | $(U-V,V)$ |

Each activating bit depends on the fixed index of its interior vector. Thus every required opposite vector uses a subset of the $j$ inverse changes. All subsets share one circuit. At each bit retain both raw directions and form the single new sum or difference. With $a$ bits already processed, the next bit takes $3^a2^{j-a-1}$ additions. Summing over $a$ gives $3^j-2^j$. The three slots therefore need
$$
 L_j(k,h)=3(3^j-2^j)kh
$$
additional operations per real contraction. This pays for every test direction before transposition. Multiplication terms retain their original input order.

For $D(u)=(2u-1)u^2$, the ordinary real fringe bill is $D(t)-D(s)$. Indeed its $t^3-s^3$ scalar products require one merge each except for the first contribution at each of the $t^2-s^2$ new outputs. Equivalently the transpose of a forward addition circuit with $a$ gates, $P$ outputs and $Q$ active inputs costs $a+P-Q$ by edge counting. This counts reused test forms and all merges with the leading outputs.

## Why placing a fringe inside a recursion can save

At the outer level take $m=2^i$ blocks per side, each of size $t$, so $n=mt$. The inner change on the leading $s$-square extends by the identity to each $t$-square. It commutes with all three outer slot maps because the two act on separate indices. Its price is paid on $4^i$ blocks before the outer maps expand to $7^i$ products. Each resulting child uses the same fringe correction. This is the part of the construction that helps even for real inputs.

The external charge and the remaining real charge are
$$
 \begin{aligned}
 E&=\tfrac34\big(i n^2+j(ms)^2\big),\\
 I&=4(7^i-4^i)t^2\\
 &\quad+7^i\left[4(7^j-4^j)k^2+7^jD(k)+D(t)-D(s)+L_j(k,h)\right].
 \end{aligned}
$$
Real cost is $E+I$. For complex matrices do both external changes on the two real coordinates, then apply the [three-real-product change](zero-section.md#moving-the-complex-split-through-the-tensor). This costs $2E+5n^2+3I$. Both charges include decoding. For example, $i=3,j=1,k=9,h=1$ at order 152 uses eight blocks of side 19. The correction is only 27 per child. At real order 227 take $i=1,j=4,k=7,h=1$ on a core of 226 and tile the last row and column at side one.

## Removing terms that vanish under padding

For the alternate witness let $m=2^j$ and write $n=mk+v$ with $1\le v\le m$. Pad to $S=m(k+1)$. In each dimension keep all $m$ labels in the first $k$ layers and only labels $0,\ldots,v-1$ in the last. Each of the $7^j$ words in the binary tensor gives three product-form supports on pairs of labels. For a slot support $P$ record
$$
 u=\min_{(a,b)\in P}a,\quad z=\min_{(a,b)\in P}b,\quad
 c=\min_{(a,b)\in P}\max(a,b).
$$
If the first index is in the last layer, require $u<v$. For the second require $z<v$, and if both are there require $c<v$. These are necessary and sufficient for a nonzero slot, including the test. Compute the minima recursively by prepending a bit pair. Equal high bits add their common place value to the old $c$. Unequal bits make the larger coordinate determine the maximum, so use its own minimum plus the place value. Minimize over the available high pairs.

For each word sum over the eight possible subsets of row, middle and column in the last layer. A surviving subset of size $a$ contributes $k^{3-a}$ scalar products. Denote the total by $R$. Paying the full forward maps gives
$$
 E=\tfrac34 j S^2,\qquad J=3(7^j-4^j)(k+1)^2.
$$
The real bill is at most $2R+E+J-n^2$ by transposition. In complex coordinates apply the external changes before the three-real split. The two input and one forward test changes for that split together cost $4S^2$. Three copies of the remaining forward maps and surviving products give at most
$$
 6R+2E+4S^2+3J-2n^2.
$$
All output coordinates remain active since the restricted tensor is ordinary multiplication. Dead gates may be deleted, and the full forward counts remain upper bounds.

## Reproduction and limits

Run `python3 -B -S binary_fringe.py`, or add `--table` for every comparison. Rows give field, order, control, previous menu, including faces, including both, core, tile and their recipes. A face recipe lists $i,j,k,h$. The [checker](binary_fringe.py) uses depths up to five for each stage and tries every allowed $k$. It verifies all binary coefficients, the three local dual pairings, the shared direction circuits and the cropped-word recurrence against expanded supports through depth three. It independently scans all border choices at selected orders.

Across orders 1 through 227 the enlarged menu wins at 166 real and 216 complex orders against the control, saving at least 1% at 98 real and 110 complex orders. Against the previous menu it improves 143 real and 110 complex prices. Real ties remain at 1 through 25 and at pairs $a,a+1$ for
$$
 a\in\{28,32,36,40,44,48,56,64,72,80,88,96,112,128,144,160,192,224\}.
$$
Complex orders 1 through 11 still tie. A tie describes the tested recipes only.
