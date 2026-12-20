# Simultaneous matrix products from nine cyclic torsors

**Result.** Write $q=t^3$ and $m=t+1$ for any positive integer $t$. For arbitrary complex matrices of order $q$, the following bounds suffice to compute a batch. The linear maps use rational coefficients.

| Simultaneous products | Bilinear products sufficient |
|---:|---:|
| 23 | $m^9+6m^8+6m^7$ |
| 24 | $m^9+6m^8+8m^7$ |
| 28 | $m^9+9m^8+30m^7+m^6$ |
| 29 | $m^9+9m^8+32m^7+2m^6$ |

For the same **28 simultaneous products**, [Solomonik and Bläser, equation (156)](https://arxiv.org/pdf/2610.26563v2#page=29) give $m^9+9m^8+35m^7+4m^6$. The improvement in the displayed bounds is **$5m^7+3m^6$**. Even our 29-output bound is below that 28-output count by $3m^7+2m^6$. These are comparisons of constructions. No claim of minimal rank or priority is needed.

The batch size matters for one large product. The 23-product formula fits the complete size-three outer decomposition. Two batches of 24 exhaust the 48 terms of a size-four decomposition. The [all-order proof](order-cover.md) uses 24 and 29 alone. The [linear work analysis](batch-linear.md) charges additions and scalings separately for the 24-product schedule.

## The sections and their common origin

This construction uses centering and aggregate corrections from [Solomonik and Bläser, Sections 5–6](https://arxiv.org/pdf/2610.26563v2#page=14). Our work here concerns the explicit choice of supports, removal of redundant corrections for the 28-product restriction and the finite compositions. The shared-origin argument uses a product of cyclic torsors. No elliptic curve operations are needed.

For each of nine coordinates take a set $T$ on which $\mathbb Z/m$ acts freely and transitively. Pick an origin $o$ in that set. Let $\delta_a$ indicate the point reached from $o$ by translation by $a$, and put $\mathbf 1=\sum_a\delta_a$. For $1\le a\le t$ take
$$
P_a=\delta_a-\delta_0,\qquad Q_a=\delta_a-\mathbf 1/m.
$$
Each section has zero sum. Also $\sum_{x\in T}P_a(x)Q_b(x)=\delta_{ab}$. Translating the two sections together preserves this identity. Translating only one generally changes the pairing. Evaluation on the $m$ points realizes an ordinary contraction of dimension $t$. Different coordinates may have different origins when the two active slots in each coordinate use the same frame.

## Encoding one product per tripartition

Write $F=\{0,\ldots,8\}$. The [certificate](centered.py) lists ordered tripartitions $(U_s,V_s,W_s)$ of $F$ into three sets of size three. For example, the first row of the 24-product list is $(478,023,156)$, with each digit denoting a coordinate. A row index uses the three digits in $V_s$, the summation index uses $W_s$, and the column uses $U_s$. Each digit ranges over $1,\ldots,t$. The three slots of $\sum_{i,k,j}X_{ik}Y_{kj}Z_{ij}$ therefore omit $U_s,V_s,W_s$ respectively.

Encode an entry along each of its six active coordinates by a section with the appropriate digit. Use $P$ on the earlier of the two active slots in the order $X,Y,Z$ and $Q$ on the later. An omitted coordinate contributes the constant one. Extend by linearity to functions $X_s,Y_s,Z_s$ on the nine-fold product. Summing their pointwise product over all nine torsors gives exactly the desired trilinear form, by the nine dual pairings.

The main aggregate sums all the $X_s$ together, and likewise $Y_s$ and $Z_s$. Multiply the three sums pointwise and sum over the grid. Its bilinear cost is $m^9$, because the third factor specifies linear output weights. For a mixed choice $(i,j,k)$ of blocks from the three sums, consider how many of $U_i,V_j,W_k$ contain each label.

* Exactly two omissions leave one centered section, so the whole mixed contribution vanishes.
* If there is no such label, put $R=U_i\cap V_j\cap W_k$. At each of these replicated coordinates the integrand is constant.
* If there is no such label and $R$ is empty, the three chosen sets partition $F$. Exhaustive checking of the lists shows this happens only for $i=j=k$.

The last point is a finite support check independent of $t$. All entries of all three input lists can vary freely. In particular, substituting correlated linear forms from the outer matrix decomposition is valid.

## Cancelling replicated choices

For a deletion set $D$ keep in each slot only terms whose omission set contains $D$. Sum the product of the three aggregates over the remaining $9-|D|$ coordinates. Denote this contraction by $A_D$. Its cost is $m^{9-|D|}$. The empty deletion is the main aggregate. In
$$
\sum_D c_D\,m^{|D|} A_D
$$
the multiplier on the original choice with replicated set $R$ is $\sum_{D\subseteq R}c_D$. This follows because deleting a replicated coordinate removes exactly a factor of $m$. Set $c_\varnothing=1$. Process actual nonempty replicated sets by increasing cardinality, setting $c_R=-\sum_{D\subsetneq R}c_D$ and taking omitted coefficients to be zero. Any ordering in which proper subsets come first works. All required coefficients for these lists are $(-1)^{|D|}$ or zero.

For the 23 and 28 lists, delete row 11 (one-based) from the 24 and 29 lists respectively. In the resulting 28 list the pair $\{1,6\}$ never occurs as an entire surviving replicated set. The triple $\{1,6,7\}$ does occur. With the pair left out, that triple already has coefficient $1-3+2=0$. This removes both a pair correction and a triple correction relative to applying inclusion–exclusion to its full downward closure.

| Batch | Total choices | Diagonal | Zero by centering | One replicated | Two replicated | Three replicated | Corrections of sizes 1, 2, 3 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 23 | 12,167 | 23 | 11,600 | 509 | 35 | 0 | 6, 6, 0 |
| 24 | 13,824 | 24 | 13,184 | 574 | 42 | 0 | 6, 8, 0 |
| 28 | 21,952 | 28 | 20,714 | 986 | 222 | 2 | 9, 30, 1 |
| 29 | 24,389 | 29 | 23,026 | 1,074 | 258 | 2 | 9, 32, 2 |

The last column counts the distinct nonzero corrections, with each correction charged once. Summing their costs and the main aggregate proves the bounds.

## Finding and testing the lists

There are $\binom93\binom63=1680$ candidates. The search kept each slot injective and forbade off-diagonal choices unless either a label was omitted twice or a replicated label belonged to a designated correction set. For 24 products the designated labels were $0,\ldots,5$, and for 29 products they were all nine labels. A randomized local search removed a few rows and greedily refilled the support. This discovery procedure gives no optimality conclusion. The complete integer witnesses suffice to reproduce the mathematical results without a search.

Run `python3 -B centered.py` with NumPy. It recomputes the mixed choices, signed coefficients and rank polynomial of each list. It also executes a complete exact test at $t=2$ with integer inputs, using $mQ$ in place of $Q$ and checking against $m^9XY$ for each output. All 6,656 scalar entries are checked. The [rational execution](batch_linear.py) additionally tests the grouped 24-product implementation and its operation counters.

The [outer composition check](batch_composition.py) uses the pinned Lille formulas with denominators cleared in each slot. Run `python3 -B batch_composition.py` to verify the entire product at orders 31, 39, 63 and 64. The checks include unused batch slots, padded entries, all four batch sizes and the final block transpose. Small orders test the identities. The large-order counts are derived from those identities.
