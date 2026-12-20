# Reconstructing correction sums on whole tiles

**Result.** The two elliptic interpolation relations can save both multiplications and additions at every tile width. For the explicit circuit below, switching on the relations removes at least $1/384$ of the input-dependent complex products. The reduction includes diagonal triangular products in both versions. No tensor power limit is needed.

The reference for this fraction is the **same transpose-based schedule** with independently computed corrections. With a common 48-term outer tensor, the complete circuit also beats a LITA-13 inner step on classical tile multiplication counts. It has a larger product count than other ways of blocking the problem, including the two-level LITA-32 circuit at 4,096. This is an arithmetic result. We have no hardware timing for this circuit.

## Why reduce before interpolating?

In the [two-level Metal experiment](matched.md) saving a little under 2% of the products required extracting extra forms, writing corrections and reading them back. The 3,072 and 4,096 implementations lost time. Here the order of the operations changes. Combine all pure terms needed by one output column **before** recovering missing values. Two omitted outer terms then require only two arrays of $d$ tiles to be reconstructed. The transpose identities below make the same reduction valid on noncommuting matrices.

## A transpose formula with symmetric diagonal terms

Take $d\times d$ arrays $A,B$ of $p\times p$ complex tiles. Pair adjacent row indices by an involution $\sigma$ with $f=d\bmod 2$ fixed points. Use ordinary transpose throughout. The following is the paired-row identity of [Rosowski, Theorems 4 and 5](https://arxiv.org/pdf/1904.07683#page=7), in involution notation.

$$
\begin{aligned}
S_{ijk} &= A_{ik}+B_{jk}^{\mathsf T},\\
P_{ijk} &= S_{ijk}S_{\sigma(i),k,j}^{\mathsf T},\\
H_{ij} &= \Big(\sum_k S_{ijk}\Big) A_{\sigma(i),j}^{\mathsf T},\\
Q_j &= \sum_k B_{jk}^{\mathsf T}B_{kj},\\
(AB)_{ij} &= \sum_k P_{ijk}-H_{ij}-Q_j.
\end{aligned}
$$

Indeed, expanding the second factor of $P$ yields $A_{\sigma(i),j}^{\mathsf T}+B_{kj}$. The terms containing $A_{\sigma(i),j}^{\mathsf T}$ sum to $H_{ij}$. The other terms sum to $(AB)_{ij}+Q_j$. No factors have been commuted.

Transposition exchanges the two members of $(i,j,k)\leftrightarrow(\sigma(i),k,j)$, and also exchanges $(j,k)$ with $(k,j)$ in the pure terms. At each fixed point the matrix is of the form $XX^{\mathsf T}$. Form only its upper triangle and reflect. With classical width-$p$ dot products, the numbers of scalar dot products for one complete outer term are

| Part | Length-$p$ dots |
|---|---:|
| $P$ | $(d^3p^2+fdp)/2$ |
| $H$ | $d^2p^2$ |
| $Q$ | $(d^2p^2+dp)/2$ |

For example, $P$ has $(d^3-fd)/2$ two-element orbits and $fd$ diagonal products costing $p(p+1)/2$ dots each. The same counting applied to the $d$ fixed points of $Q$ gives its row. Transposing a stored value is free in this arithmetic model. A kernel may have to move it.

## Applying the two translations to a sum of ordered products

Use the [sparse Lille size-4 decomposition](tile_basis.py) as the outer tensor. Write $B_t=\sum_a v_{ta}B^{(a)}$ for its 48 right operands. For each of the [two disjoint eight-point configurations](two-orbit-interpolation.md), in the actual coefficient frames we have $\sum_t \lambda_t v_tv_t^{\mathsf T}=0$. Then

$$
\sum_t\lambda_t Q_j(B_t)
=\sum_{a,b,k}\Big(\sum_t\lambda_t v_{ta}v_{tb}\Big)
(B^{(a)}_{jk})^{\mathsf T} B^{(b)}_{kj}=0.
$$

All ordered coefficients vanish individually. In particular the relation is valid with complex entries, and it would need a different check for conjugate transpose. Compute $P,H$ for all 48 terms. Compute $Q$ for 46. Recover the two omitted arrays from their respective seven neighbors. For each array entry the seven coefficients fall into two absolute magnitudes, one equal to 1 and the other equal to 4 or $1/4$. Group the signed values of each magnitude first. This costs six additions or subtractions and one real scaling per complex entry.

Only $2d$ sums are recovered. Omitting two sets of $Q$ removes $2d(d-1)$ tile additions. Recovery uses $12d$ tile additions and $2d$ real tile scalings. Consequently the linear work also **strictly decreases for $d>8$** when a complex addition and a real scaling of a complex number each cost two real operations. At $d=8$ the linear costs tie.

This schedule needs no bank of individual pure products. Accumulate each $B_{jk}^{\mathsf T}B_{kj}$ into $Q_j$ and its transpose into $Q_k$ for $k\ne j$. For interpolation keep one additional array of $d$ tiles. Accumulate the signed terms of nonunit magnitude first, scale the array in place, then add or subtract the unit terms. Finish the seven source terms before that support's pivot. Disjointness allows the same array to serve both supports. A concrete implementation still has to pay for synchronization and any extra data movement.

## Arbitrary matrix order and a finite crossover

Set $d=13$. For **every** positive order $n$ take $p=\lceil n/52\rceil$, pad both inputs to $52p$, and crop the output. The schedules here all do the same padded work. The zero padding can be expensive at small $n$. The table does not assume free pruning. Denote the dot counts with independent and reconstructed corrections by $D_0,D_1$. Then

$$
D_0=64896p^2+624p,\qquad D_1=64727p^2+611p,\qquad
\frac{D_0-D_1}{D_0}=\frac{169p+13}{64896p+624}\ge\frac{1}{384}.
$$

This isolates the elliptic interpolation. Each dot takes $p$ input-dependent complex products. As another comparison, run [LITA-13 with its 1,379 products](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/README.md#lita-odd) on the same tiles within the same 48 terms. It needs $66192p^2$ dots. The difference $1465p^2-611p$ is positive for every integer $p\ge1$. Most of that difference comes from the transpose schedule itself.

### Charging additions and coefficient operations

The following cost is for ordinary complex multiplication with four real multiplications and two real additions, plus two real additions for a complex sum. One complex dot costs $8p-2$ real operations. A multiplication by a signed real coefficient costs two, with signs folded into additions or subtractions. We exclude memory transfers, address arithmetic, and padding and cropping copies.

The sparse common outer schedule uses 504 additions and 196 nonunit real scalings on blocks of side $13p$ when each linear combination is formed separately. Inside each term, form $d^3$ shifts. For the sums in $H$ form the row sums of $A$ and the transposed row sums of $B$ once, then combine them, costing $2d(d-1)+d^2$ additions. Output assembly costs $d^2(d-1)+2d^2$ additions for the mixed sums and two corrections. This gives $2d^3+4d^2-2d$ private tile additions. Add $d(d-1)$ per evaluated $Q$ and the interpolation costs above. Totals are

$$
\begin{aligned}
F_0 &= (8p-2)D_0 + 2p^2(700\cdot169+249600),\\
F_1 &= (8p-2)D_1 + 2p^2(700\cdot169+249470).
\end{aligned}
$$

Thus $F_0-F_1=(8p-2)(169p^2+13p)+260p^2>0$. Even if we give the LITA-13 inner step **all** of its linear maps free, its cost with the same outer maps is $F_L=(8p-2)66192p^2+2p^2(700\cdot169)$. Therefore

$$
F_L-F_1=p\big[(1465p-611)(8p-2)-498940p\big].
$$

The bracket is a quadratic with positive leading coefficient. It is negative at 1 and 43 and positive at 44, hence the strict improvement holds for all $p\ge44$, or **every order $n\ge2237$**, in this schedule comparison. Below that cutoff the comparison against the free-linear-map lower bound is insufficient to claim a win. Counting three-real-product complex arithmetic or using other blockings changes this threshold.

| Actual order | Tile width | Products with LITA-13 inside | Independent transpose | With two orbits | Real operations saved by orbits alone | $F_L-F_1$ |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 20 | 529,536,000 | 519,417,600 | 518,060,400 | 10,825,880 | −108,918,760 |
| 2,048 | 40 | 4,236,288,000 | 4,154,342,400 | 4,143,505,600 | 86,568,560 | −60,683,920 |
| 2,237 | 44 | 5,638,499,328 | 5,529,308,928 | 5,514,887,664 | 115,217,960 | 17,326,760 |
| 3,072 | 60 | 14,297,472,000 | 14,019,782,400 | 13,983,231,600 | 292,124,040 | 707,264,520 |
| 4,096 | 79 | 32,635,237,488 | 32,000,153,328 | 31,916,748,604 | 666,748,940 | 2,615,836,940 |

**Limitation.** At 4,096, a single LITA-32 level with classical width-128 tiles takes $14180\cdot128^3=29{,}737{,}615{,}360$ complex products. It already beats the product count in the last row. The proof makes no claim about the best decomposition at that order or about latency.

[Executable checks](transpose_panels.py) verify the full outer tensor and the ordered coefficient identities over the rationals. They also execute the triangular dot schedule, reconstruct the correction sums, compare them with direct evaluation and check every padded output on small complex fixtures including odd and even orders. The private and pure dot counts are checked separately. Run `python3 -B transpose_panels.py` with NumPy and access to the pinned Lille archive.
