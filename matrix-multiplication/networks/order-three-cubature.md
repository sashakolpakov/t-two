# Recovering four paths from a three-by-three product

Can a choice of moment conditions determine the measurements of a multiplication algorithm? For three-by-three real matrices, one model with a positive four-point integration rule determines a 25-product algorithm up to changes of basis. Its thirteen distinct measurements in each matrix slot are differences of ten terminal potentials. Four paths of length three connect the same two terminals, with a single additional edge joining the endpoints. The paths can be read back from the linear dependencies of the measurements.

The simplex multiplication identity is due to Grochow and Moore. The questions here concern the freedom in a weighted rule, recovery of the path structure, and the coefficient cost within its orbit. The moment conditions are a choice of model. Global minimization over all real decompositions of the three-by-three tensor is a separate question. [Grochow and Moore, *Designing Strassen's algorithm*](https://arxiv.org/abs/1708.09398) · [T-two's unrestricted measure formulation](continuum.md)

## From moments to measurements

Choose a finitely supported random column vector in three-dimensional Euclidean space with zero mean and identity second moment. Let $X,Y,Z$ be independent copies. Then

$$
\operatorname{tr}(ABC)=\operatorname{tr}(A)\operatorname{tr}(B)\operatorname{tr}(C)
+\mathbb E\big[(X^T A(Y-X))(Y^T B(Z-Y))(Z^T C(X-Z))\big].
$$

In the expansion, choosing the forward difference endpoint at every slot gives the trace of the product by the identity second moments. Choosing the backward endpoint everywhere gives the negative product of traces. Each of the six other choices contains a vector appearing exactly once, so its mean is zero.

A positive finite rule needs at least four support points. Its vectors must span three dimensions while admitting a nontrivial dependence with their positive probabilities as coefficients. Four points suffice. For example choose equal probabilities on

$$
(1,1,1),\quad(1,-1,-1),\quad(-1,1,-1),\quad(-1,-1,1).
$$

Write $x_i$ for a support point, $q_i$ for its probability and $y_i=q_i x_i$. With four points define $b_{ij}(A)=y_i^T A(x_j-x_i)$. Any repeated index in the three-cycle makes a difference zero, leaving exactly

$$
\operatorname{tr}(A)\operatorname{tr}(B)\operatorname{tr}(C)
+\sum_{i,j,k\ \mathrm{distinct}} b_{ij}(A)b_{jk}(B)b_{ki}(C).
$$

One multiplication of two linear forms per summand suffices since the third factor supplies the output coefficients. There are 24 ordered triples of distinct indices.

**Which four-point rules can occur?** Form the square matrix with columns $\sqrt{q_i}(1,x_i^T)^T$. The moment equations make its rows orthonormal, so its columns are orthonormal as well. Thus $x_i^Tx_j=\delta_{ij}/q_i-1$ and

$$
y_l^T(x_j-x_i)=\delta_{lj}-\delta_{li}.
$$

Take the equal-weight example as reference, denoted by a superscript zero. Both lists of four $y_i$ span three dimensions with unique relation $\sum_i y_i=0$, up to scale. Consequently one invertible matrix $S$ takes every $y_i^0$ to $y_i$. The displayed pairing forces every difference to be $S^{-T}(x_j^0-x_i^0)$. Thus the coefficient matrices of the measurements, in the Frobenius pairing, all transform by the same conjugation. Positive unequal weights produce the same equivalence class of algorithms.

## Recovering the terminal potentials

Fix the right matrix slot. It has the trace measurement and twelve $b_{ij}$, $i\ne j$. The three differences $x_j-x_i$ for fixed $i$ span three dimensions by the preceding pairing identity. Hence the twelve coefficient matrices span all nine dimensions, since the four $y_i$ span the left factor.

For each endpoint index $j$, the moment equations give

$$
\sum_{i\ne j} y_i(x_j-x_i)^T=-I.
$$

These are four independent relations among thirteen measurements, one on each disjoint triple together with the trace. The dimension count shows that they span every relation. After changing the signs of the twelve measurements, each triple sums to the trace. In a combination of the four relations, every nonzero coefficient brings in all three members of its triple. This shows that the only minimally dependent sets of size four are the trace together with one such triple. Their common ray identifies the trace, and the remaining directions split into the four paths even after an invertible change of coordinates.

Ground one terminal at zero and give the other the trace potential. On each path place its three signed measurements in any order and integrate the differences from the ground. The triple sum reaches the trace at its other endpoint. The eight interior potentials and the trace give nine independent coordinates for the right matrix, since their differences recover the spanning measurements. The internal order and the vertex names are choices.

The central channel costs one product. Fixing $b_{jk}$ leaves two possible $i$'s. Their left forms are independent because their left factors $y_i$ are independent, and their output forms are independent because the two differences $x_i-x_k$ are independent. Thus their grouped current has rank two. There are thirteen measurement directions and exactly $1+12\cdot2=25$ products in this representation. The one-trace pencil model in T-two gives the same total through seventeen measurement directions. [Operator currents and trace pencils](channels.md)

## Is 25 forced by these measurements?

Yes. Allow each measurement any linear current $F$ from the left matrix $A$ to the output. Require their weighted sum to equal $R_B(A)=AB$ for every $B$. The number of products needed on an edge is precisely the rank of its current, by ordinary matrix rank factorization. The least total for these thirteen directions is 25.

To see the lower bound, fix one path, ending at index $j$. Restrict $B$ to $u y_j^T$ with $u\perp y_j$. The trace vanishes. The pairing identity above shows that the only possible nonzero measurements are the three incoming $b_{ij}$, $i\ne j$, with values $y_i^Tu$. They range over the whole zero-sum plane, since their sum vanishes and the four $y_i$ span. The required operators on this plane are

$$
A\longmapsto (A u)y_j^T .
$$

For two independent $u\perp y_j$, their combined row spaces have dimension six because the two values $Au$ can each be prescribed freely in three dimensions. Write $L_j$ for that six-dimensional subspace of linear functionals on $A$. It lies in the span of the row spaces of the three path currents, so each path needs total rank at least six.

If the total were 24, the central current would vanish and every path would spend exactly six. The three row spaces on each path would have direct sum $L_j$. Let $W_j=\{v y_j^T:v\in\mathbb R^3\}$ be the common output space of the displayed restricted operators. Project the three path currents to the output quotient by $W_j$. Every zero-sum combination vanishes, so the three projected currents are equal. Their row spaces lie in disjoint summands of $L_j$, forcing the common projection to vanish.

Each path current would therefore take values in $W_j$ and depend only on $A$ evaluated on $y_j^\perp$. Choosing a basis $u_1,u_2$ of that plane, each current is a sum of two maps $A\mapsto D_s A(u_s y_j^T)$ for suitable three-by-three $D_s$. Take the partial trace on the column index of an operator on matrices, i.e. sum its three diagonal blocks when inputs and outputs are grouped by columns. For $A\mapsto D A M$ this gives $(\operatorname{tr}M)D$. Here $y_j^Tu_s=0$, so every path current has zero partial trace. At $B=I$ the required operator is the identity on three-by-three matrices, whose partial trace is $3I$. With no central current this is impossible. The tetrahedral construction attains the resulting lower bound of 25. This optimality permits arbitrary currents while keeping just the thirteen right measurement directions fixed.

The same argument gives an exact restricted optimum in every square order $n\ge2$. A centered isotropic rule on $n+1$ affinely independent points yields one common edge and $n+1$ paths of length $n$. Each path's restrictions have joint row span of dimension $n(n-1)$. Equality on every path with zero common current would again force zero partial trace at $B=I$. The lower bound is consequently $(n+1)n(n-1)+1=n^3-n+1$. The distinct triples of the simplex and the central trace attain it.

## Which realization minimizes coefficient growth?

Allow the three independent basis changes preserving multiplication,

$$
A\mapsto U^{-1}AV,\qquad B\mapsto V^{-1}BW,\qquad C\mapsto W^{-1}CU .
$$

For each term let its weight be the product of the three Frobenius norms of its linear forms. For every $p>0$ the minimum of the separated power sum *on this orbit* is

$$
(3\sqrt3)^p+24(3\sqrt6/4)^p .
$$

In the regular tetrahedron each $y_i$ has norm $\sqrt3/4$ and each difference has norm $\sqrt8$. The trace has norm $\sqrt3$. These give the displayed weights. Under arbitrary basis changes the central weight is bounded below by $3\sqrt3$ since $\|M\|_F\ge\sqrt3|\det M|^{1/3}$ and the three determinants telescope.

For the other weights, the four normalized vertex directions and the twelve normalized oriented differences are unit tight frames, each with average outer product $I/3$. The first identity follows by summing the displayed vertices, and the second by expanding the differences and using that the vertices sum to zero. For either frame $F$ and invertible $S$, the spectral theorem and scalar concavity of the logarithm give

$$
\frac{1}{|F|}\sum_{f\in F}\log\|Sf\|
\ \ge\ \frac{1}{2|F|}\sum_{f\in F} f^T\log(S^TS)f
=\tfrac13\log|\det S|.
$$

In the 24 ordered triples each vertex occurs equally often in each position, as does each directed difference. A basis change $U$ acts by $U^{-T}$ on the vertex in the first slot and by $U$ on the difference in the third slot. Their average logarithmic changes therefore sum to at least zero. The same argument applies to $V,W$. The geometric mean of the peripheral weights is thus at least $3\sqrt6/4$, and the arithmetic-geometric mean inequality gives the power bound. Equality requires equality in the frame inequality on every vertex. Each vertex would then be an eigenvector of the relevant positive definite matrix. Since the four are pairwise nonorthogonal and span three dimensions, the matrix must be scalar. This applies independently in each index space. Orthogonal changes and scalar rescalings attain equality.

The minimum total mass is about $49.28697$. The separated cost at $p=0.1$ is about $26.68412$, below the 27 unit-weight terms of classical multiplication. The two separated costs cross at $p\approx0.11797874$. Other three-by-three decompositions may have smaller cost.

Run `python3 -B -S order_three_cubature.py` in this directory. The program checks all 729 tensor coefficients, checks the grouped currents and the six-dimensional path restrictions, recovers the four dependent quadruples from the measurements, and verifies the squared frame weights using exact arithmetic. [Executable check](order_three_cubature.py)
