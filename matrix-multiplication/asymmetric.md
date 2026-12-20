# Unequal digit lengths at orders 4,096 and 6,144

One [23-product centered batch](centered.md) can evaluate most of a square matrix product at either order. The idea is to let each cyclic torsor have its own size. The outer algorithm has exactly 23 terms, but different terms can require different rectangular products. Matching these shapes to batch positions leaves only seven of the terms with any residual work.

| Order | Schedule | Centered batch | Residual products | Total complex products | [Earlier menu](batch-comparison.md) | Reduction |
|---:|---|---:|---:|---:|---:|---:|
| 4,096 | Bilinear | 8,575,746,048 | 567,161,280 | **9,142,907,328** | 9,298,091,736 | 1.669% |
| 6,144 | Bilinear | 26,107,052,608 | 1,359,843,516 | **27,466,896,124** | 28,988,558,632 | 5.249% |
| 6,144 | Mixed | 26,107,052,608 | 836,096,460 | **26,943,149,068** | 27,959,551,965 | 3.635% |

The earlier menu uses equal digit lengths, a common square size for the outer terms and the padding choices described in the comparison. The table measures changes in the whole construction, including the block splits and residual strategy. It does not isolate the support choice. At 4,096 the earlier mixed count of 8,839,129,726 remains lower than the bilinear count above. Only the bilinear rows give upper bounds on tensor rank. All rows count input-dependent scalar products. They give no timing or numerical accuracy result.

## One grid, several rectangular formats

In the [centered construction](centered.md#the-sections-and-their-common-origin) give label $j$ a digit of length $t_j$ and a cyclic torsor of order $m_j=t_j+1$. Choose one order of the three omission masks for the entire batch. Denote the reordered masks in row $s$ by $(A_s,B_s,C_s)$, supplying the row, inner and column digits. Thus $X_s$ omits $C_s$, $Y_s$ omits $A_s$ and the test factor $Z_s$ omits $B_s$. This common permutation of the slots preserves the list of replicated intersections over all mixed choices. Write $L(D)=\prod_{j\in D}t_j$. Row $s$ now computes an independent matrix product of format

$$
\big(L(A_s),L(B_s),L(C_s)\big).
$$

For each digit use a primal centered section on the earlier active factor and its dual on the later one. Their pairing is the Kronecker delta on that digit. Centering still kills every choice having a label omitted twice. For a label omitted three times, summation over that coordinate gives the scalar $m_j$. Hence for a deletion set $D$ the weight is $(-1)^{|D|}\prod_{j\in D}m_j$. The cancellation test for replicated labels is unchanged. With $\mathcal D$ the 13 deletion sets including the empty set returned by the [23-row certificate](centered.py), the total charge is

$$
G=\sum_{D\in\mathcal D}\prod_{j\notin D}m_j.
$$

Labels are zero-based. At 4,096 set $t_0=12$ and all other digit lengths to 11. Each row has two dimensions of 1,331 and one of 1,452. At 6,144 set $t_3=t_8=12$ and all others to 13. The possible dimensions are 1,872, 2,028 and 2,197. The bilinear schedules use $(A,B,C)=(U,V,W)$ in the [stored list](centered.py). The mixed schedule uses $(U,W,V)$.

## Trimming the 23 outer terms

Use [Ballard, Ikenmeyer, Landsberg and Ryder, Appendix A.3](https://arxiv.org/pdf/1801.00843#page=27) in the [stored order](check.py), with the two cubes first, followed by each numbered orbit and its two cyclic shifts. The [checker](asymmetric.py) verifies every coefficient of this outer tensor. Partition each matrix index into three groups of the following lengths.

| Order and schedule | Rows $I$ | Inner indices $J$ | Columns $K$ |
|---|---|---|---|
| 4,096 bilinear | (1331, 1434, 1331) | (1331, 1434, 1331) | (1331, 1434, 1331) |
| 6,144 bilinear | (2088, 2028, 2028) | (2028, 2028, 2088) | (2088, 2028, 2028) |
| 6,144 mixed | (2028, 2028, 2088) | (2028, 2028, 2088) | (2028, 2028, 2088) |

For each index set pad its three groups to their maximum length with trailing zeros. This gives a valid outer tensor application, since each block participates in the same row, contracted and column frames as before. For one outer term write its factors as $F(X),G(Y),H(Z)$ in the trace pairing $\operatorname{tr}(FGH)$. Let $r(F)$ denote the largest row-group length present in the support of $F$, and $c(F)$ the corresponding maximum column length. Define the other four lengths the same way. Under this trimming rule the term uses a box with side lengths

$$
(x,y,z)=\big(\min(r(F),c(H)),\ \min(r(G),c(F)),\
                      \min(r(H),c(G))\big).
$$

Indeed, beyond either adjacent length one factor vanishes in every scalar summand. After the product, add each output coefficient to the corresponding block in the transposed trace order, using only the common extent. This proves correctness even if some linear forms include blocks of different shapes.

The permutations in [the implementation](asymmetric.py) send each outer term to one batch row. With capacity $(a,b,c)$ that row evaluates the prefix box with lengths $(\min(x,a),\min(y,b),\min(z,c))$, using zeros for any unused capacity. The assignments were found by matching terms to rows using the cost of the omitted part. Reproduction uses the stored permutations and needs no optimizer.

**Slot discipline.** The two bilinear plans keep $X$ in the first aggregate and $Y$ in the second throughout. Only the mixed plan allows an individual row to use capacities $(c,b,a)$ by computing $Y^{\mathsf T}X^{\mathsf T}$ and transposing the result. This is valid because all row products are correct simultaneously for arbitrary values of the two lists. It makes the aggregate linear forms depend on both inputs. In the mixed schedule the transposed batch positions are 3, 4, 10, 11, 19 and 22.

## Charging the residual rectangles

Start with the full box. Pick a coordinate, evaluate its excess slice beyond the prefix, then shorten that coordinate to the prefix length. Repeat on the other two coordinates. Each excess slice is one rectangular multiplication. For a row or column slice the result goes to that strip. For an inner slice it is added to the affected outputs. The pieces are disjoint in the three contraction indices, and together with the prefix they exhaust the full box. We choose the least cost among the six orders.

For each residual format $(x,y,z)$ divide all three sides into $d$ groups with padding. Set $(a,b,c)=(\lceil x/d\rceil,\lceil y/d\rceil,\lceil z/d\rceil)$. Use the [ordinary padded composition](order-cover.md#a-finite-construction) of cost $B(d)$ on blocks, searching $1\le d\le240$. The cost is $B(d)abc$ for the bilinear plans. The mixed plan uses $B(d)$ times the [scalar pairing count](batch-comparison.md#allowing-mixed-scalar-products-and-a-narrower-core) $\lfloor b/2\rfloor(ac+a+c)+(b\bmod2)ac$.

| Plan | Residual shape | Multiplicity | $d$ | Outer bases | Products each |
|---|---|---:|---:|---|---:|
| 4,096 bilinear | (103, 1331, 1434) | 7 | 103 | 4 × 26 | 70,219,968 |
| 4,096 bilinear | (103, 1434, 1434) | 1 | 103 | 4 × 26 | 75,621,504 |
| 6,144 bilinear | (60, 2028, 2088) | 3 | 60 | 2 × 30 | 98,910,420 |
| 6,144 bilinear | (156, 2088, 2088) | 2 | 174 | 4 × 44 | 238,159,872 |
| 6,144 bilinear | (216, 2088, 2088) | 2 | 232 | 4 × 58 | 293,396,256 |
| 6,144 mixed | (2028, 60, 2088) | 3 | 30 | 30 | 58,158,852 |
| 6,144 mixed | (2088, 156, 2088) | 2 | 84 | 2 × 42 | 142,836,750 |
| 6,144 mixed | (2088, 216, 2088) | 1 | 110 | 4 × 28 | 188,302,464 |
| 6,144 mixed | (2088, 2088, 156) | 1 | 32 | 32 | 187,643,940 |

Shapes are grouped up to permutation in the bilinear rows and up to row/column exchange in the mixed rows, since these preserve the respective costs. The program prints the ordered shapes. For example, $d=103$ pads to $104=4\cdot26$ after the block split. Even restricting residuals to one base from the original list through size 64 gives counts 9,225,838,848, 27,710,322,496 and 26,973,401,452 in table order.

## Verification

Run `python3 -B asymmetric.py` with NumPy. The program verifies the 729 outer coefficients and the 12,167 ordered choices in the centered construction. At the listed full orders it checks the permutations, every box decomposition, the aggregate grid charges and the costs of the rectangular multiplications. It uses the same outer rank formulas as the earlier menu.

For a complete integer test the 4,096 plan is reduced to order 25 with group lengths (8, 9, 8) and digits 2 and 3. The 6,144 plans are reduced to order 13 by replacing 2,028 with 4 and 2,088 with 5 and using digits 1 and 2. The assignments, transpose choices and slicing orders are retained. The tests evaluate all grid corrections with unbounded integers, compare every ordered product and check every final output against direct multiplication. Small residuals use direct multiplication or scalar pairing for these identity checks. The full-order counts are derived algebraically.
