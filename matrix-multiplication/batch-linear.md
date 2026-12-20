# Charging the linear work of 24 centered products

At order **16,384**, the centered schedule below uses at most **8,598,497,941,332 ordinary real operations**. The cheaper of two specified LITA compositions uses 14,522,728,989,032. At **32,768** the comparison is 60,506,642,080,588 against 94,718,550,801,408. These are reductions of **40.79%** and **36.12%** in arithmetic. The counts include forming and decoding the outer products, centering, every correction and output reconstruction.

| Order | Reference, outer level first | Reference real operations | Reference with all constant scales free | Centered real operations | Reduction against free scales |
|---:|---|---:|---:|---:|---:|
| 16,384 | $16\cdot32\cdot32$ | 14,900,696,263,680 | 12,175,534,260,416 | 8,598,497,941,332 | 29.38% |
| 16,384 | $22\cdot22\cdot34$ padded to 16,456 | 14,522,728,989,032 | 11,909,826,251,032 | 8,598,497,941,332 | 27.80% |
| 32,768 | $32\cdot32\cdot32$ | 94,718,550,801,408 | 77,434,908,206,528 | 60,506,642,080,588 | 21.86% |

Both sides operate on arbitrary dense complex matrices. A complex product costs six real operations, a complex addition or subtraction costs two, and scaling a complex entry by a fixed real scalar costs at most two. Signs can be folded into sums. A transpose only changes the indexing. These schedule comparisons exclude data movement, coefficient generation, indexing and allocation. Different addition chains, blockings, numerical stabilization or a hardware implementation can change the comparison. No speedup or optimality claim follows from the table.

## The centered aggregate

Use the [24 tripartitions](centered.py) of nine labels $F=\{0,\ldots,8\}$. Row $i$ consists of the omitted triples $(U_i,V_i,W_i)$. The active row, inner and column labels for that product are respectively $V_i,W_i,U_i$. Each label has $t$ values before centering, so the product order is $q=t^3$. Set $m=t+1$. Here $t=16$ and $q=4096$.

The construction follows Solomonik and Bläser, [*Simultaneous Matrix Multiplication by Tensor Contraction Aggregation*, §5.6](https://arxiv.org/pdf/2610.26563#page=16), especially equations (82) and (92). We use the exact corrected aggregate. The [§6](https://arxiv.org/pdf/2610.26563#page=19) limiting argument is unnecessary. In place of an orthonormal centering matrix we use a rational dual pair
$$
P=\begin{bmatrix}I_t\\-\mathbf1^\top\end{bmatrix},
\qquad Q=P(I_t-\mathbf1\mathbf1^\top/m).
$$
Both have zero column sums and $P^\top Q=I_t$. On each label of a given row, apply $P$ in the earlier active slot and $Q$ in the later one, in the order left, right, output. Thus the left array uses six $P$ maps, the right uses three $Q$ maps on $W_i$ followed by three $P$ maps on $U_i$, and the output uses six transposed $Q$ maps at decoding. The third slot is the variable of a bilinear pairing over $\mathbb C$, with ordinary transpose.

For a deletion set $D$, each slot includes exactly the rows whose omitted triple contains $D$. Sum their centered arrays by broadcasting over the remaining omitted labels. Multiply the left and right sums entrywise on $F\setminus D$. Transpose the third sum map to distribute the result to its rows, and weight each contribution by $(-m)^{|D|}$. A coordinate active in only one of three selected arrays kills the cross term by centering. When all three omit a nonempty common set, inclusion–exclusion cancels the terms that survive centering. The [support certificate](centered.py) checks all $24^3$ choices, showing that the remaining terms are diagonal. In those terms $P^\top Q$ supplies each contraction.

There is one main aggregate, six singleton deletions and eight pair deletions. Their total number of input-dependent complex products is
$$
R=m^9+6m^8+8m^7.
$$
The schedule forms each centered array once and reuses it for every deletion.

## Linear cost of one batch

**Centering.** On one fiber $P$ copies $t$ entries and appends their negative sum. Charge $t$ linear operations including the sign. For $Q$, compute $u=-\sum_j x_j/m$, append $u$ and return $x_j+u$ for the first $t$ entries. That costs $2t$. For $Q^\top$, subtract the mean of all $m$ entries from the first $t$, at cost $2t+1$. The encoder and decoder traverse the fibers in opposite orders. There are $m^j t^{5-j}$ fibers per row at stage $j$ of the forward map, giving the combined cost
$$
E=24\sum_{j=0}^5m^j t^{5-j}
 \left[t+\begin{cases}2t&j<3\\t&j\ge3\end{cases}+(2t+1)\right].
$$

**Sum trees.** Each original array has six active coordinates. When possible, first sum arrays with a common omitted pair on seven coordinates. Then sum these subtotals on eight coordinates using a common omitted singleton. Finally combine the remaining groups on all nine coordinates. Four singleton groups cover the main aggregate in each slot, so only three main sums require the full $m^9$ grid. For a singleton deletion, sum the pairs containing that label before combining them. For a pair deletion, combine the participating rows directly on the seven-coordinate grid.

A node omitting $S$ with $a$ children uses $a-1$ binary sums on arrays of length $m^{9-|S|}$. The [explicit trees](batch_linear.py) assign each participating row to exactly one branch per aggregate. Summing these charges across the 15 aggregates gives the following forward costs, in complex additions.

| Slot | $m^9$ | $m^8$ | $m^7$ |
|---|---:|---:|---:|
| Left $H_U$ | 3 | 16 | 52 |
| Right $H_V$ | 3 | 17 | 57 |
| Third $H_W$ | 3 | 16 | 52 |

**Output.** Transposing one broadcast from an array of length $b$ to length $a$ requires $a-b$ additions to marginalize back to length $b$. At a parent of length $a$ with child lengths $b_j$ the transposed cost is $\sum_j(a-b_j)$. Subtracting the forward charge leaves $a-\sum_j b_j$. The difference telescopes across the tree to the root length minus the sum of leaf lengths. Combining contributions to the same leaf across trees gives the total transposed sum cost
$$
H_W+R-24m^6.
$$
Apply each nontrivial correction coefficient **after marginalization**. There are 62 participating third-slot leaves in the 14 corrections, hence at most $62m^6$ real scalings of complex entries. Decode after combining all contributions.

The resulting upper bound in real operations is
$$
B(t)=6R+2\left[E+H_U+H_V+H_W+R-24m^6+62m^6\right].
$$
At $t=16$ the batch costs 163,725,130,527 complex products and at most 4,287,504,919,466 total real operations.

## Outer maps and the references

The outer bilinear schemes are from the [Lille collection](https://fmm.univ-lille.fr/), with [the sparse basis change](tile_basis.py) for size 4 and termwise unit normalization for size 8. A linear form of length $k$ uses $k-1$ sums. Charge a scale for every nonunit magnitude. We use the same rules on the [pinned LITA generator](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/scripts/lita.py) with the [sparse factorization](lita_factored.py). In each input slot count the lift, adjustment and final forms separately. Count the three corresponding transposed stages in reverse order for the output.

| Base | Terms $r$ | Complex sums $a$ | Real scales $s$ |
|---|---:|---:|---:|
| Lille 4 | 48 | 504 | 196 |
| Lille 8 | 336 | 12,128 | 2,224 |
| LITA 16 | 2,228 | 26,050 | 10,802 |
| LITA 22 | 5,130 | 55,199 | 19,550 |
| LITA 32 | 14,180 | 139,234 | 39,890 |
| LITA 34 | 16,766 | 162,367 | 44,822 |

The outer schemes have exactly two and fourteen batches respectively. An identity for arbitrary independent products also holds when their inputs are linear functions of two common matrices. The total for a Lille level of order $b$ is
$$
(r_b/24)B(t)+2q^2(a_b+s_b).
$$
For a LITA order sequence $(b_1,\ldots,b_k)$ the evaluated schedule costs
$$
6\prod_i r_{b_i}
+2\sum_i(a_{b_i}+s_{b_i})
 \left(\prod_{j<i} r_{b_j}\right)\left(\prod_{j>i} b_j^2\right).
$$
Each level acts on all terms of its predecessors and on all entries of a remaining submatrix. We minimize over the permutations of each indicated multiset of levels, including in the comparison with all $s_{b_i}=0$. This leaves the addition chains fixed. The padded reference evaluates the whole padded product.

## Limiting the size of each temporary array

At $m=17$ a single full $m^9$ grid would require about 884 GiB in complex64. A second choice of trees allows the root products to be streamed, with at most $m^6$ entries **per proper internal table per slice**. The concurrent working set includes multiple such arrays and the original data.

For the main aggregate the alternate trees omit neither label 2 nor label 0 at any singleton node. Every pair node retains label 2. Fix label 2 and form the pair tables on the six remaining active coordinates. Then fix label 0 to form the singleton tables, taking slices of the pair tables or broadcasting if they omit label 0. Traverse the remaining seven root coordinates, forming each product and accumulating its child marginals. Transpose the singleton stage once per inner slice and finish the pair stage once per outer slice. When a child omits the inner label, its marginal accumulates across those slices. This uses the same number of additions as the unsliced tree because each marginal of length $k$ starts with one copy and takes $k-1$ additions. A singleton correction needs only the first slicing step on a label common to all its pair nodes. A pair correction can stream its root directly into the leaf marginals.

The alternate covers change the three rows of the sum table to $(3,17,51)$, $(3,18,56)$ and $(3,19,49)$. They add $5(m^8-m^7)$ complex sums per batch. The revised real totals are **8,729,806,316,692** at 16,384 and **61,425,800,708,108** at 32,768. Both remain lower than the three corresponding references even when those references have free scales. This calculation gives a possible traversal. It gives no device memory measurement or floating-point stability bound.

## Verification

Run `python3 -B batch_linear.py` with NumPy. The checker builds both sets of trees, verifies the slice conditions, executes every aggregate using exact rational arithmetic at $t=2$, and checks all 1,536 outputs against 24 ordinary eight-by-eight products. It compares operation counters for the executed maps with their symbolic counts. The small fixtures materialize the trees and verify the slicing conditions separately. The large-order results are evaluations of the formulas.

Use `python3 -B batch_linear.py --check-sources` to regenerate the single-level costs. This additionally requires PyTorch and network access. It retrieves the pinned Lille and LITA sources, verifies both Lille tensors and checks that the sparse LITA stages compose to the original rational forms. That last check assumes the underlying LITA identities. The [separate exact LITA-32 certificate](retained-advantage.md#reproducible-exact-certificate) verifies the size-32 base.
