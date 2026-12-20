# Two excluded points in a 14-product aggregate

[Solomonik and Bläser](https://arxiv.org/pdf/2610.26563v2#page=42) give a family of 14 simultaneous products of order $q=t^3$ on a grid of $(t+1)^9$ points. We use their support **ex14**, in their row order. A different choice of sections makes some products identically unnecessary. At $t=8$ we need **378,519,960** of the 387,420,489 points. The maps use only copies, sums and differences. The [arithmetic comparison](arithmetic-cover.md) places small matrix blocks at the surviving points and charges all linear operations.

## The section choice

Keep the [omission convention](centered.md#encoding-one-product-per-tripartition) for the nine cyclic torsors. Every label is always active in exactly one slot. The labels in that slot are

| Left | Right | Output test |
|---|---|---|
| 3, 4, 5 | 0, 6, 8 | 1, 2, 7 |

For a given label call this slot the center. Assign the two other slots distinct excluded points, 0 and 1, in slot order. In each row exactly one of these partners is active. If its excluded point is $r$, enumerate the other $t$ points in increasing order as $x_a$. Use the sections
$$
E_a=\delta_{x_a},\qquad P_a=\delta_{x_a}-\delta_r
$$
in the active partner and center respectively. An omitted factor is constant one. The center and its partner in each row use the **same** $r$, which may vary between rows. The pair contracts to $P^\top E=I$ and the center sums to zero.

Take the sum of all encoded left inputs, the sum of the right inputs and the sum of the test variables. Multiply these pointwise and sum over the nine coordinates. For a mixed choice of rows $(i,j,k)$, if two of $U_i,V_j,W_k$ share a label, that coordinate has just the center active. Summation over it kills the term. There is no triple omission. The [finite certificate](sparse_grid.py) checks all $14^3$ triples and finds disjoint sets exactly for $i=j=k$. There each coordinate pairs two sections, giving the desired matrix contraction. This also proves the restriction to the final 13 rows.

The output map is the ordinary transpose of the test-variable map. Thus only the two input slots need to be multiplied. The scalar coefficients commute with all blocks and every left block multiplies a right block in that order. Consequently the construction works on arbitrary $k\times k$ blocks, producing simultaneous products of order $kt^3$.

## Counting the occupied grid

For slot $s$ write $D_s$ for the set of labels where the current grid point equals the excluded point for that slot. A center contributes no label to its own $D_s$. The three sets are disjoint, and at each other label there are $t-1$ ordinary choices. A row in slot $s$ vanishes unless $D_s$ is contained in its omitted set. Let $\mathcal H_s$ be the set of all subsets of that slot's omission sets. The number of block products sufficient is therefore
$$
R_p(t)=\sum_{\substack{D_s\in\mathcal H_s\\D_1,D_2,D_3\text{ pairwise disjoint}}}
(t-1)^{9-|D_1|-|D_2|-|D_3|}.
$$
Grid points with no ordinary coordinates have multiplicity one, including when $t=1$. The coefficients in **ascending powers of $t-1$** are

| $p$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 13 | 13 | 300 | 1425 | 2850 | 2961 | 1782 | 651 | 144 | 18 | 1 |
| 14 | 14 | 342 | 1566 | 3024 | 3060 | 1809 | 654 | 144 | 18 | 1 |

The full-grid polynomial is $((t-1)+2)^9$. Its coefficients dominate those of $R_{14}$, strictly in degree zero, proving a saving for every positive integer $t$.

**Why distinct points help.** Fix one label and all other coordinates. If any slot already lacks a surviving row, the fiber is empty. Otherwise the center stays available and each partner can eliminate at most one point. It eliminates a point only if all its surviving rows use that label actively and agree on its excluded point. Making each partner consistent across its rows and separating the two points thus maximizes omissions on every such fiber. Apply the change one coordinate at a time. This proves minimal structural occupancy within these single-point embeddings and the stated centering rule. It gives no lower bound on tensor rank.

## Linear work for 14 products

Each leaf encodes three $P$ axes and three $E$ axes. A $P$ map appends a signed sum, charging $t$ scalar operations per fiber including a possible sign. Its transpose takes $t$ differences. The $E$ maps place or gather entries without arithmetic. All three slots together cost at most $42\sum_{i=0}^2 m^i t^{6-i}$ scalar linear operations for $m=t+1$.

Each of the three binary trees in [the checker](sparse_grid.py) sums rows, broadcasting a coordinate only when a subtree first needs it. A node with omission intersection $O$ has storage on the occupied entries of its remaining coordinates. Let $D$ range over the subsets of the node's individual omission sets after removing $O$, counting each subset once. Its occupied length is
$$
L=m^3\sum_D t^{6-|O|-|D|}.
$$
Indeed all three center axes are dense. On every other axis outside $O$ there is one excluded point and $t$ ordinary choices for this slot. At a fork with children of lengths $L_j$ and intersections $O_j$, the addition count is
$$
\sum_j L_j m^{|O_j|-|O|}-L.
$$
Only entries present in both expanded children need sums. The trees were selected by minimizing this recurrence over binary splits of subsets at $t=8$. The proof only requires the displayed witnesses.

For the transpose each child gathers over its broadcast coordinates. Its cost is $L_j(m^{|O_j|-|O|}-1)$. The difference from the forward cost telescopes to root length minus the sum of leaf lengths. Write $H_s$ for the total forward count in each tree. For the original comparison the [counter](sparse_grid.py) uses the conservative subtraction $14t^6$ for the leaves, retaining a slack of $14(m^3-t^3)t^3$. Its bound on linear operations is
$$
A_{14}(t)=42\sum_{i=0}^2m^it^{6-i}+\sum_s H_s+L_{\rm test}-14t^6.
$$
At $t=8$ every $H_s=749{,}481{,}984$, $L_{\rm test}=384{,}445{,}440$, and $A_{14}=2{,}666{,}552{,}320$. A complex sum counts as two real operations. For block order $k$ multiply the map costs by $k^2$.

Run `python3 -B sparse_grid.py`. The checker enumerates both support polynomials, compares the full 14-row tree costs with actual occupied-array overlaps, and checks 26,595 output entries across batches of 13 and 14 products. At $(t,k)=(2,2)$ it multiplies noncommuting blocks over the Gaussian integers via three real products and compares with four direct real products. At $(3,1)$ it uses ordinary integer entries. The test computes the transpose directly by marginalizing each row. The tree formula above counts the equivalent shared transpose. The [projected trees](projected-grid.md) save additional operations by removing intermediate entries that no retained product uses.

## Traversal and working storage

For the 14-product trees, visit the grid in lexicographic order of labels $(6,2,5,4,3,0,8,1,7)$, outermost first. Compute an input node's entry on first use, and finish a transposed node's marginal on its last contribution. These events occur in the projected lexicographic order of that node's active coordinates, since first and last use respectively fill the missing coordinates with their minimum and maximum. Zero contributions can be represented implicitly.

If a node omits $O\ne\varnothing$ and the first omitted axis has zero-based position $j$, the first $j$ axes are active. No entry remains live across a change in this prefix. Thus the node needs at most $m^{9-|O|-j}$ blocks at once. A fully active node can stream its value into its parent or children. The [counter](sparse_grid.py) gives 22,579,753 internal cache blocks at $t=8$ over the three trees, plus at most $42m^3t^3=15{,}676{,}416$ occupied leaf blocks. This keeps the arithmetic bound unchanged.

For a single batch at $t=8,k=4$, those tables with eight bytes per complex entry would take about 4.56 GiB, compared with 46.18 GiB for a single full $9^9$ array of such blocks. This comparison covers table payloads only. Inputs, outputs, outer maps, transient values, storage for partial GEMMs and indexing are additional. The bound does not establish a particular device's memory use, stability or speed.
