# What the 23 products reveal about three-by-three multiplication

Three exact tests use the same decomposition of the real tensor $T(A,B,C)=\operatorname{tr}(ABC)$. They settle the nine cases left by the [ordinary flattening check](../check.py), test whether the seven-edge potential picture of the [two-by-two continuum problem](continuum.md) extends to this algorithm, and determine the minimum number of products once the right measurement support is fixed. The input is the cyclic 23-term formula in Appendix A.3 of [Ballard, Ikenmeyer, Landsberg and Ryder](https://arxiv.org/abs/1801.00843).

## Replacing two orbits

The formula consists of two cubes and seven orbits of three products each. Fix five entire orbits, subtract their 15 products from $T$, and allow arbitrary changes in all eight remaining products. **The remainder has exact tensor rank eight for every choice of the five fixed orbits.** Thus no such replacement gives 22 products. The statement concerns this neighborhood of this formula. The fixed orbits are part of its hypotheses.

Call the remainder $S$. Its eight given terms supply the upper bound. Number the seven orbits 62 through 68 as in the source. Each remainder is cyclically invariant, so all three ordinary matrix flattenings have the same rank. An ordinary flattening proves the lower bound eight in 12 of the 21 cases.

For six of the others, contract the first mode along the three vectors $((i+1)^d)_{i=0}^8$ for $d=2,3,4$, in row-major entry order. Call the three resulting $9\times9$ matrices $X,Y,Z$. Form the exterior flattening

$$
K(S)=\begin{pmatrix}0&Z&-Y\\-Z&0&X\\Y&-X&0\end{pmatrix}.
$$

On a simple tensor $a\otimes b\otimes c$ this is a $3\times3$ skew-symmetric matrix tensored with $bc^T$. Its matrix rank is at most two. Hence $\operatorname{rank} K(S)>14$ excludes every sum of seven simple tensors. Exact rational elimination yields the following ranks.

| Free orbits | Rank of $K(S)$ |
|---|---:|
| 62, 67 | 15 |
| 63, 65 | 16 |
| 63, 68 | 16 |
| 65, 66 | 16 |
| 65, 68 | 16 |
| 66, 68 | 16 |

Both flattening arguments also bound border rank since matrices of bounded rank form a closed set. Thus 18 of the remainders have border rank eight.

### The three singular cases

The last three remainders span seven dimensions in each mode. If one were a sum of seven simple tensors, its seven second factors and its seven third factors would each form a basis on the respective spans. A first-mode covector avoiding the seven first-factor kernels would give a slice of rank seven. Such a covector exists over the reals and over the complex numbers.

In the given eight-term formula, however, *every* first-mode slice has rank at most six. Index the cubes 0 and 1. Index the cyclic rotations of the first free orbit 2, 3, 4, and those of the second free orbit 5, 6, 7, in the order $(a,b,c),(b,c,a),(c,a,b)$. The entries below are pairs of terms having proportional factors in the specified slot.

| Free orbits | Second factors | Third factors |
|---|---|---|
| 62, 64 | 3, 6 | 2, 5 |
| 63, 64 | 3, 5 | 2, 7 |
| 64, 66 | 4, 5 | 3, 7 |

Indeed, each slice is $B\operatorname{diag}(\alpha) C^T$, where $B,C$ have the eight second and third factors as columns. Cauchy–Binet expands any seven-row, seven-column minor over common seven-element column subsets. Deleting just one of the eight indices always leaves at least one of the two proportional pairs intact, since the pairs are disjoint. Every summand of every such minor vanishes. This contradicts the required rank-seven slice and proves the exact rank bound. The argument leaves the border rank of these three remainders undetermined.

## Can edge potentials recover the given algorithm?

In the two-by-two model, one slot's projective measurement directions can be recovered as differences of free vertex potentials, up to changes of basis and individual nonzero scales. For this 23-term algorithm that representation is impossible. The obstruction can be read directly from the right measurement vectors.

Globally number the two cubes 0, 1 and then the seven triples in order 62 through 68, using the rotations above. In the nine-dimensional coefficient space for a right linear form $f$, contract the span of forms numbered 2, 3, 6, 7, 10, 11 and 16. They are independent. The quotient map

$$
f\longmapsto (f_{11},f_{13}+f_{33})
$$

annihilates all seven and has rank two. The images of forms 0, 1, 5 and 18 are respectively $(0,1),(1,0),(-1,-1),(-1,-2)$. Deleting the remaining forms leaves four distinct projective directions spanning a plane. This configuration is the uniform matroid $U_{2,4}$.

For graph edge differences, contracting an independent set of edge vectors amounts to identifying the endpoints of those forest edges. Deleting a vector deletes its edge. Any resulting rank-two graph configuration can have at most three nonparallel, nonzero directions. Its nontrivial components are either one three-vertex component, or two two-vertex components. This contradicts the four computed directions. Cyclic symmetry gives the same obstruction in every slot. It applies to free potentials and allows arbitrary graphs and changes of basis. More general constrained measurements and other three-by-three formulas remain possible.

## Recovering the cost from the right measurements alone

Prescribe exactly the 20 distinct projective right measurements of the published formula. Require each of these directions to occur at least once and allow arbitrary left forms and output coefficients. **The minimum is 23 scalar products.** The published decomposition attains the bound. Two evaluations certify optimality on this fixed support.

Number each direction by its first global term index as above. At fixed $B$, the operator $R_B\colon A\mapsto AB$ acts on three independent rows, so its rank is $3\operatorname{rank}B$. Each product whose right form is nonzero at $B$ contributes at most one to that operator rank. Consider

$$
B_1=\begin{pmatrix}-1&0&0\\0&0&-1\\0&0&0\end{pmatrix},
\qquad
B_2=\begin{pmatrix}0&-1&0\\1&-1&1\\1&-1&0\end{pmatrix}.
$$

| Probe | Indices of nonvanishing directions | Rank of $R_B$ | Products required beyond one per active direction |
|---|---|---:|---:|
| $B_1$ | 1, 3, 5, 15, 20 | 6 | 1 |
| $B_2$ | 0, 6, 10, 11, 17, 18, 19 | 9 | 2 |

The two sets are disjoint, so their distinct excesses add. Each of the other eight prescribed directions also requires a product. The total is at least $6+9+8=23$. This solves the inverse cost problem with all 20 right directions fixed and both other slots free. Allowing the right support to shrink changes the lower-bound problem.

Run the [checker](two-orbit-residuals.py) with Python's standard library. It compares all 729 tensor coefficients, verifies the ordinary and exterior ranks by rational elimination, checks the quotient and proportional pairs, and evaluates both right probes.

```sh
python3 -B -S matrix-multiplication/networks/two-orbit-residuals.py
```
