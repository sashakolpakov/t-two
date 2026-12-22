# A local obstruction to shortening the scalar formula

Consider the square commutative formula in the [research archive](../RESEARCH.md), with $n\ge3$ over $\mathbb C$. Select two or three multiplication gates. Keep all other gates and their output coefficients fixed. **The same outputs cannot be recovered using fewer products in place of the selected gates**, even allowing arbitrary complex linear forms in all the input entries and arbitrary linear recombinations of the replacement products.

Write $q_t$ for the quadratic polynomial computed by gate $t$, and $w_t$ for its column of coefficients across the $n^2$ output entries. The contribution of the selected set $S$ is $\sum_{t\in S}w_t q_t$. We use the dimension of the span of its output polynomials and, where necessary, the rank of a quadratic form in that span.

## Which selections need a quadratic-rank test?

All the $q_t$ are linearly independent. In any relation, the monomial $a_{ij}b_{jj}$ first forces the coefficient of correction $ij$ to vanish, for every $i,j$. With corrections removed, the monomial $a_{ij}a_{ik}$ singles out the mixed product for row $i$ and pair $j<k$. What remains consists of distinct monomials $b_{jk}b_{kj}$. Consequently the dimension of the span of the selected output polynomials equals the rank of the columns $w_t$ for $t\in S$. Using $r$ products can span at most $r$ dimensions.

Write $e_{ij}$ for an output coordinate vector. Up to sign, the three types of columns are

| Gate | Output column |
|---|---|
| Correction at $ij$ | $e_{ij}$ |
| Mixed product in row $i$ for $j<k$ | $e_{ij}+e_{ik}$ |
| Shared product for $j<k$ | $\sum_i(e_{ij}+e_{ik})$ |

No two columns are proportional. Among triples, the only dependencies are $e_{ij}, e_{ik}, e_{ij}+e_{ik}$. To see this, first take columns within a single row. View $e_j+e_k$ as an edge between vertices $j$ and $k$. Two distinct edges have at least two unshared endpoints, so their linear combination with both coefficients nonzero cannot be a singleton. Three distinct edges either have an endpoint of degree one, which forces its edge coefficient to vanish in any relation, or form a triangle, whose incidence determinant is $\pm2$. A combination of two distinct singletons gives an edge only when they are its endpoints.

Local columns in different rows have disjoint row supports, so any dependence among at most three local columns must already occur within one row. Three shared columns restrict to three distinct edges in any row. For a triple mixing shared and local columns, there is a row untouched by either local column since $n\ge3$. Restricting there forces the coefficient of each shared column to vanish, as the one or two shared edges in that row are independent. This accounts for all cases.

## The dependent triples still need three products

The exceptional triple is formed by two corrections and their common mixed product. Add its contributions to outputs $ij$ and $ik$. The resulting quadratic form is

$$
a_{ij}L_j + a_{ik}L_k + 2(a_{ij}+b_{kj})(a_{ik}+b_{jk}),
\qquad L_j=b_{jj}-\sum_{\ell\ne j}(a_{i\ell}+b_{j\ell}),
$$

where $L_k$ is defined by the same formula. The six displayed linear factors are independent. The diagonal variables $b_{jj}, b_{kk}$ distinguish $L_j,L_k$, and the off-diagonal variables $b_{kj},b_{jk}$ distinguish the two mixed factors from $a_{ij},a_{ik}$. In these six coordinates the Hessian has three nonsingular two-by-two blocks and hence rank six. Each product of two linear forms has Hessian rank at most two. Two products could therefore give rank at most four in any linear combination of the outputs. This excludes the last triples.

## Finite verification

The checker uses exact polynomial expansion, column ranks and Hessian ranks. These counts cover every choice at each size. [Checker](scalar_reductions.py)

| Size | Pairs excluded by output rank | Triples excluded by output rank | Further triples excluded by Hessian rank six |
|---:|---:|---:|---:|
| 3 | 210 | 1,321 | 9 |
| 4 | 1,035 | 15,156 | 24 |
| 5 | 3,570 | 98,720 | 50 |

## Four gates at sizes 3, 4 and 5

Extending the enumeration to all quartets gives a stronger obstruction for the three tested sizes. The Hessian column below counts quartets admitting a contraction of rank eight. Three products could give rank at most six.

| Size | Quartets checked | Excluded by output rank | Excluded by Hessian rank | Remaining |
|---:|---:|---:|---:|---:|
| 3 | 5,985 | 5,802 | 174 | 9 |
| 4 | 163,185 | 162,042 | 1,119 | 24 |
| 5 | 2,024,785 | 2,020,295 | 4,440 | 50 |

The checker compares the complete set of remaining quartets to the following family. Choose a row $i$ and columns $j<k$. Take their two corrections, mixed product, and shared product. Set $x=a_{ij},\ y=a_{ik},\ u=b_{kj},\ v=b_{jk}$. Together with $L_j,L_k$, these are six independent coordinates. The output span of the residual consists of the quadratics

$$
Q=\alpha xL_j+\beta yL_k+(\alpha+\beta)(x+u)(y+v)+\gamma uv.
$$

Indeed, another row supplies $uv$ alone up to sign, and outputs $ij$ and $ik$ distinguish the two corrections. This space has dimension three. If three products were sufficient, their three quadratic polynomials would span it. In particular it would contain three linearly independent products.

It contains only one line of products. When $\alpha\beta\ne0$, set $u=v=0$. The Hessian on $(x,y,L_j,L_k)$ has determinant $\alpha^2\beta^2$, so $Q$ has rank at least four. If only $\alpha$ is nonzero among $\alpha,\beta$, then

$$
Q=\alpha x(L_j+y+v)+u\bigl(\alpha y+(\alpha+\gamma)v\bigr).
$$

The four factors in this sum are independent for every $\gamma$, giving rank four. Interchanging $x,y$ and $u,v$ gives the case with only $\beta$ nonzero. A product of linear forms has rank at most two, so only multiples of $uv$ remain. This excludes every remaining quartet.

Thus any single-product saving in these particular size-3, size-4 or size-5 circuits must change at least five of the original contributions, counting a change in a gate's output weights as a change in its contribution. Optimality among all formulas remains open from these checks.

## Five to seven gates at size 3

For the 21-product formula we also tested every selection of five, six or seven gates. A replacement with one fewer product failed in every case. **A 20-product construction must change at least eight contributions** to this formula under the same rules. The checker uses the row and column permutation symmetries, verifying each permutation on the actual gate factors and output weights before testing orbit representatives. [Checker](five_gate.py)

| Selected gates | Subsets | Excluded by output rank | By Hessian rank | By dimension of low-rank span | By exterior flattening |
|---:|---:|---:|---:|---:|---:|
| 5 | 20,349 | 18,651 | 1,437 | 261 | 0 |
| 6 | 54,264 | 44,607 | 6,552 | 3,087 | 18 |
| 7 | 116,280 | 78,543 | 17,568 | 19,674 | 495 |

For the low-rank span test, let $W$ be the $d$-dimensional residual output space and $r$ the proposed product budget. If $W$ lies in the span of $r$ product quadratics, row reduction gives it a basis in which each element uses at most $r-d+1$ products. Each such basis element has Hessian rank at most $2(r-d+1)$. To bound the span of these elements, use the independent *original* gate quadratics as coordinates. On a support of $k$ nonzero coefficients the Hessian factors as $FDF^\top$. Here $F$ has the $2k$ original linear factors as columns and $D$ is an invertible direct sum of scaled exchange matrices. If $F$ has rank $s$, Sylvester's inequality gives Hessian rank at least $2s-2k$. The checker discards supports exceeding the upper bound, then computes the dimension of the span of all the remaining coordinate subspaces intersected with $W$. A span of dimension less than $d$ excludes the replacement.

For the last column, write the output Hessians as a tensor with a $d$-dimensional output slot. In the order-$p$ exterior flattening a single product acts as wedging with its output vector tensored with its Hessian. Its rank is at most $2\binom{d-1}{p}$. An exact flattening rank above $2r\binom{d-1}{p}$ rules out $r$ products even when all their factors and output weights can vary.
