# A limit on compact six-label grids

**Within the two-star construction below, seven binary rows cannot replace the eight classical rows of the [cycle](cycle-eight.md). With eight classical rows, all three omission graphs must be $K_{2,4}$.** The certificate uses a necessary parity condition on mixed terms. It leaves open other section maps, repeated omission edges, different products and circuits that combine several grids.

## Why try a smaller grid?

For digit length $t$, take the [revised full cycle](aligned-maps.md) on side $d=2t^2$ with classical point products of side $k$. Write $R$ for retained points and $L$ for the mean of the three forward map charges. Transposition and classical assembly give
$$
 C=2Rk^3+3Lk^2-(dk)^2.
$$
The prices below count real arithmetic with free signs and copies. The last column is the **strict upper limit** on $L$ to beat the [saved revised price](practical-orders.tsv) with the same $R,d,k$.

| Side | $t$ | $k$ | $R$ | Current $L$ | Cycle $C$ | Saved price | Required $L$ below |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 8 | 4 | 820,325 | 1,043,455 | 154,825,296 | 132,206,976 | 572,240 |
| 1,024 | 16 | 2 | 31,969,861 | 37,769,055 | 963,697,860 | 888,964,992 | 31,541,316 |

These are two specific placements. The obstruction concerns the algebra of a proposed replacement, independently of these costs.

## Scope

* There are six labels and three slots $A,B,Z$ with $Z$ the row-column output test. Each row partitions the labels into three pairs, one omitted pair per slot. In each slot the pairs are distinct and admit a vertex cover of size at most two. This lets the slot sum be built from two stars.
* The rows carry all eight terms of classical binary matrix multiplication, or all seven signed terms of the [fixed binary identity](transported.py), assigned bijectively. Their matrix forms act on the four blocks entrywise. The slot leaves use the four remaining labels for the four digit positions, with arbitrary consistent digit orders. The contraction multiplies the three slot sums and sums over the grid. The diagonal terms alone give the required product, so all off-diagonal terms must cancel. Leaf signs are free.
* A nonpartition contributes zero. For a partition we require the following test. There is one common choice of raw digit tensor in each slot, independent of the block and row, such that **each partition contributes the product of its three block forms times an odd integer**. This condition concerns evaluation before any cancellation across partitions.

For example take the normalized [weighted sections](weighted-sections.md#one-change-of-section) at even $t\ge6$ with alternating weights. Use digit indices $a,b,c=1,3,5$ starting at zero. Their physical coordinates are $3,5,7$ in every active map. They have equal weight. Put
$$
 f_A=e_a-e_b,\qquad f_B=e_a-e_c,\qquad f_Z=e_b-e_c .
$$
In slot $s$ substitute each free block variable times $f_s^{\otimes4}$. Every active sum cancels on these differences, leaving the same two physical entries up to sign. The omitted factor is one. Every pair from distinct slots shares precisely one coordinate and has weighted contraction $\pm1$. Each partition uses one pair at every label. Nonpartitions have a label omitted twice or three times, so vanish by the zero mean or zero total weight. This also works for irregular cuts retaining the common $\{a,b,c\}^2$ in each of the two ordered digit pairs of every block. On larger classical point blocks one may restrict all three to a single common scalar position.

## A finite parity test

Represent a slot by its omission graph on the six labels. A label outside all three chosen covers would have degree at most two in each graph. Its degree sum would then be at most six, whereas every diagonal uses it once, giving seven or eight. Thus the covers consist of three disjoint pairs exhausting the labels. Name these pairs $(0,1),(2,3),(4,5)$. Each graph chooses its edges among the eight cross edges from its pair to the four other labels and the edge within its pair. In particular with eight rows every label occurs in each graph, since on five vertices a two-vertex cover permits only seven edges.

Enumerate the triples of graphs whose degrees at each label sum to the row count. Identify choices related by flips within the three pairs and by simultaneous permutations of slots and their pairs. Enumerate every triple of edges whose union has size six. A diagonal matching chooses triples using each edge once. The remaining triples are exactly the mixed partitions.

Let $U_i,V_i,W_i$ be the three block directions of a row reduced modulo two. For a mixed partition selecting rows $i,j,k$, the common test gives the coefficient tensor $U_i\otimes V_j\otimes W_k$ modulo two. Cancellation requires their sum to be zero. The reduction is applied to the integer coefficients **after** the test, so no division in characteristic two is needed.

For seven rows try all $7!$ assignments. The checker packs the 64 coefficients into bits and uses exclusive-or. To justify permuting the slots it checks that the two adjacent transpositions preserve the three spaces of binary linear relations under common term permutations $(0,1,3,2,6,5,4)$ and $(0,6,3,2,4,5,1)$ respectively, in zero-based image notation. Equal relation spaces give isomorphic spans carrying each listed vector to its counterpart. Hence the zero test is invariant.

For eight rows a code has three bits. Slot $s$ reads the two bits other than $s$. Vanishing means every triple of block addresses occurs evenly among mixed partitions. Slot permutations simply permute the code bits and the block coordinates. A common bitwise translation permutes the four blocks in each slot, so one can fix the first code to zero and try $7!$ assignments.

| Rows | Degree-compatible graph triples | Representatives | Diagonal matchings | Matchings with passing assignments |
|---:|---:|---:|---:|---:|
| 7 | 536 | 21 | 35 | 0 |
| 8 | 29 | 3 | 11 | 4 |

All four passing matchings have only cross edges, hence all three graphs are $K_{2,4}$. Each has eight mixed partitions and eight passing assignments after normalization. The other two graph types have 12 or 14 mixed partitions and no passing assignment. Passing the parity test alone does not prove a tensor identity. The [cycle proof](cycle-eight.md#sections-and-cancellation) supplies the actual signed cancellation in one construction.

Run `python3 -B -S compact_grid.py` to reproduce the counts, check the ordinary-digit test against the active maps at lengths 8 and 16 and compare the two concrete circuit prices.
