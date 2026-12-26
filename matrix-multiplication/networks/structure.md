# Which graph and block sizes does a multiplication tensor determine?

A tridiagonal matrix times a dense matrix has a distinguished path of row indices and a freely permutable set of columns. Change the right input to upper triangular and its nested column supports orient that path. For order at least three this removes every nonidentity permutation preserving the index roles. The change can be recovered from the bilinear operation even after separate invertible changes of coordinates hide all entries.

The inverse has two parts. A quadratic potential gives the underlying index graph and the exact matrix multiplication factors of the operation. A cost on algorithms can then select a block computation. Several algorithms, including ones with inequivalent measurement graphs, can have the same tensor.

![At order four the three input graphs have 64, 40 and 25 paths. The output heat maps show the contribution count at every entry.](structure.png)

[General factor theorem](#which-matrix-products-factor-out) · [Recovery for arbitrary entry masks](#recovering-a-mask-from-an-unlabeled-tensor) · [Examples](#what-changes-with-the-two-inputs) · [Exact solver](structure_inverse.py) · [Checks](check_structure.py)

## Which matrix products factor out?

Start with a real trilinear form $T$ on three finite-dimensional spaces $U_0,U_1,U_2$. A bilinear product gives such a form by pairing its output with a variable linear functional. The only required labels distinguish the two inputs and the output test. Pass to the quotient by the kernel in each slot, for instance all $x$ satisfying $T(x,y,z)=0$ for every $y,z$. The result is **concise**, meaning that the three slice maps are injective. Record the discarded dimensions separately. The zero tensor carries no active graph. Assume from here that $T$ is nonzero.

Write $M_{a,b,c}(A,B,C)=\operatorname{tr}(ABC)$ for the dense product with index sizes $a,b,c$ and slot sizes $ab,bc,ca$. Call $(a,b,c)$ a uniform block size when, after three invertible changes of slot coordinates,
$$
                       T\simeq M_{a,b,c}\otimes S
$$
for a trilinear form $S$. The tensor product groups corresponding slots. In coordinates of $S$ each coefficient now multiplies a dense rectangular block product. This definition allows the unknown outer operation $S$ to have arbitrary linear structure. It also applies when the original data have tied entries.

### The potential

Use cyclic subscripts. Call the index shared by slots $v-1$ and $v$ vertex type $v$. These are rows, contracted indices and columns for $v=0,1,2$. Vary two real endomorphisms $P$ on $U_v$ and $Q$ on $U_{v-1}$. Write $T\circ_v P$ for insertion of $P$ into slot $v$. Form
$$
                D_v(P,Q)=\|T\circ_v P-T\circ_{v-1}Q\|_F^2 .
$$
The norm can be any positive definite norm from an inner product. Its zero set $E_v$ is the solution space of linear equations in $P,Q$. It is the usual adjoint algebra, or nucleus, at the shared index. There is no graph or candidate list of vertices in this minimization. A change of slot bases conjugates the solutions. The same equations follow from the first moment of a positive measure of products, so they can be evaluated before choosing an atomic decomposition. [First, Maglione and Wilson, *A spectral theory for transverse tensor operators*](https://arxiv.org/abs/1911.02518)

Two elementary facts drive the inverse.

1. The product in $E_v$ is $(P,Q)(P',Q')=(PP',Q'Q)$. This follows by transferring twice. Projection to either side is faithful by conciseness, with multiplication reversed on the second side.
2. The actions of the two adjacent algebras on each slot commute. To compare $T(P R x,y,z)$ and $T(R P x,y,z)$ move $P$ to its partner slot and $R$ to the other partner slot. The results agree for every $x,y,z$. Conciseness gives $PR=RP$.

Consequently $U_v$ is a left module for $E_v$ and a right module for $E_{v+1}$. A unit $(P,Q)$ of one algebra acts by $P$ and $Q^{-1}$ on its incident slots, preserving the tensor. These changes of variables commute with the actions from the other types.

### The exact size criterion

Decompose the semisimple quotient of each finite-dimensional algebra as
$$
          E_v/\operatorname{rad}E_v\simeq
             \prod_{s\in V_v} M_{d_s}(D_s),\qquad
          g_v=\gcd_{s\in V_v}d_s ,
$$
where $D_s$ is a finite-dimensional real division algebra. The radical is the largest nilpotent ideal. Here $d_s$ counts rows **over $D_s$**. For example a quaternion division algebra has $d_s=1$. Taking a real square root of its dimension would give an incorrect block size. We use Artin–Wedderburn for the quotient and Wedderburn–Malcev for a semisimple subalgebra mapping isomorphically onto it. Real algebras meet the separability hypothesis. [Artin–Wedderburn theorem](https://www.math.uwaterloo.ca/~f2alfais/pm445-notes.pdf) · [Wedderburn–Malcev theorem](https://arxiv.org/abs/1609.05812)

**Uniform block theorem.** The complete list of possible rectangular factors is
$$
                 a\mid g_0,\qquad b\mid g_1,\qquad c\mid g_2 .
$$
In particular the greatest common square side is $\gcd(g_0,g_1,g_2)$. A prescribed minimal or maximal computational cost is a separate constraint.

**Necessity.** The dense factor transfers every real $a$-by-$a$ matrix between its two row-index slots by left and right multiplication. Tensoring these operations with the identity on the residual slots embeds $M_a(\mathbb R)$ unitally in $E_0$. In each simple quotient component its $a$ diagonal matrix units are orthogonal idempotents summing to the identity. The off-diagonal units identify their images over $D_s$. Thus $d_s$ is a multiple of $a$. Apply the same argument to $b,c$.

**Sufficiency.** If $a\mid d_s$ in every component, the repeated diagonal copies of a real $a$-by-$a$ matrix give a unital embedding into the quotient. Lift the embedding through a semisimple complement. Do this in the other two algebras simultaneously. By commutation, each slot now carries two commuting systems of matrix units on opposite sides.

For clarity take the first slot $U_0$. Let $F_0=e_{11}U_0 f_{11}$ for the row and inner matrix units $e,f$. Every element of $U_0$ is a unique sum of $e_{i1}x_{ih}f_{1h}$ with $x_{ih}\in F_0$. Indeed expand by the diagonal idempotents and move each corner to $(1,1)$ with the inverse units. Do likewise in the other slots. In $T$, transferring a diagonal unit kills every triple with mismatched indices. Transferring off-diagonal units identifies the values at all matched indices with the same restriction $S=T|_{F_0\times F_1\times F_2}$. Thus
$$
                    T(x,y,z)=\sum_{i,h,j} S(x_{ih},y_{hj},z_{ji}),
$$
as required. This also gives the residual tensor once matrix units are chosen.

**Maximality.** Extracting the three greatest divisors leaves a residual form with no further ordinary matrix factor of any size greater than one in any index. Otherwise regrouping two successive factors multiplies their corresponding sizes, contradicting necessity. As a check on the real-field convention, quaternion multiplication and dense two-by-two real matrix multiplication both have slot dimensions $(4,4,4)$. The quaternions have invertible multiplication by every nonzero element. A nonzero singular matrix gives a singular slice of the dense tensor. These operations cannot be related by invertible slot changes. The dense tensor has square side two, while the quaternion tensor has side one.

### The underlying graph for general tensors

Instead of embedding one uniform matrix algebra, use the real matrix units of each separate $M_{d_s}(D_s)$ in the three complements. Put one vertex of weight $d_s$ at $s$, retaining the division algebra as an additional label. Between consecutive layers put the real multiplicity space
$$
       F_{st}=e^{s}_{11}U_v e^{t}_{11}.
$$
Draw an edge when $F_{st}\ne0$. The corresponding slot summand has dimension $d_s d_t\dim_{\mathbb R} F_{st}$. On a triangle $(s,t,u)$ the same corner argument leaves a residual form
$$
      S_{stu}=T|_{F_{st}\times F_{tu}\times F_{us}},
$$
with a copy of $M_{d_s,d_t,d_u}$ contracting its index coordinates. Retain only nonzero triangle forms. A general tensor needs the residual forms and their shared edge spaces. The graph alone can lose coefficients.

The weighted incidence and the residual forms up to compatible edge basis changes are intrinsic. The quotient factors are unique up to permutations and isomorphisms. Two complements are conjugate by a unit by Wedderburn–Malcev. Inside a simple factor any two full systems of $d_s$ matrix units are conjugate by choosing a basis of the first image over $D_s$ and transporting it to every other image. Each such conjugation can be implemented by a tensor-preserving change at this vertex type, leaving the other actions fixed by commutation. This proves the stated independence of choices. A decomposition into primitive idempotents by itself could leave arbitrary coordinate choices inside a symmetric class.

### An example with tied entries

For a real symmetric $n$-by-$n$ left input and a dense right input, $n\ge2$, one must preserve the equalities $A_{ih}=A_{hi}$. Treating every permitted position as an independent variable would give the dense tensor. In fact the three transfer algebras are $\mathbb R,\mathbb R,M_n(\mathbb R)$ up to the choice of opposite convention.

* A row transfer has the form $P(A)B=L(AB)$ for a linear output operator $L$. Set $A=I$ to get $L(B)=D B$ with $D=P(I)$ symmetric. Then $P(A)=D A$ must be symmetric for all symmetric $A$.
* An inner transfer satisfies $A Q(B)=P(A)B$. Again $A=I$ gives $Q(B)=D B$ and now $P(A)=A D$ must be symmetric for all symmetric $A$.
* In either case $D$ commutes with every symmetric matrix. The diagonal matrices make it diagonal, and $E_{ih}+E_{hi}$ makes every pair of diagonal values equal. Thus it is scalar.
* A column transfer has $A Q(B)=L(AB)$, so $Q=L$ commutes with multiplication on the left by every symmetric matrix. These generate the full matrix algebra by $E_{ii}(E_{ih}+E_{hi})=E_{ih}$ for $i\ne h$. Consequently $Q$ is right multiplication by $Q(I)$.

The three vertex weights are $1,1,n$. The three edge multiplicities are $n(n+1)/2,n,n$, and the largest rectangular factor is $M_{1,1,n}$. Its residual operation is symmetric matrix times vector. This example needs multiplicities even though every pair of vertices is adjacent.

## Recovering a mask from an unlabeled tensor

We now specialize to ordinary matrix entries that vary independently subject to any three zero patterns. The output mask specifies the entries to be tested. Let the active tensor be
$$
    T=\sum_{(i,h,j)\in\mathcal P} A_{ih}B_{hj}C_{ji},\qquad
    \mathcal P=\{(i,h,j): ih,hj,ji\text{ are all allowed}\}.
$$
Omit edges that occur on no triangle. On the remaining slots the tensor is concise because the slices of distinct entries have nonempty disjoint supports. The three edge spaces may be presented in arbitrary, unrelated invertible bases.

**Mask reconstruction theorem.** Up to independent permutations of the three types, the form determines precisely the following reduced graph and its multiplicities.

* For each vertex take its **link**, the bipartite graph on its neighbors in the other two types, with one edge for each triangle through the vertex. Split the vertex into one copy for each connected component of this link. Each incident edge belongs to exactly one such component. Splitting an adjacent vertex only renames the neighbor of an incident edge, so these splits are consistent.
* Within each type merge vertices with the same two neighbor sets, called twins, and record the number merged. The resulting edges are complete bipartite connections between classes. All triangles of this graph are active, with the natural multiplicities.

The theorem recovers the original active scalar graph up to relabeling when every link is connected, by expanding the twins. With disconnected links the splitting ambiguity is real. The tensor $a_1b_1c_1+a_2b_2c_2$ could use a single row with two separate inner and column indices, or two independent rows. Its coefficients are identical after renaming the edge coordinates. Splitting preserves the tensor in general. Conversely an isomorphism of the reduced weighted graphs identifies the active forms by permuting coordinates after expansion. Hence the graph is a complete invariant for these concise pattern products. Discarded dimensions must also agree to compare the original ambient forms.

### Proof from the zero sets

Fix one vertex type. Treat the third slot's coordinate slices as a family of linear maps from $U_v$ to $U_{v-1}^*$. The transfer equation says that $P$ on the domain and $Q^T$ on the target intertwine every map. In the hidden coordinate basis this family is a direct sum over vertices of this type. Within each summand the slices are zero or individual matrix units between the two sides of the link. Splitting the link separates this summand into its connected components.

Each connected component has only scalar endomorphisms. Indeed commuting with a single matrix unit forces the corresponding target column and domain row to be diagonal with the same diagonal value. Every coordinate occurs, and connectivity propagates that value. Two such components are isomorphic exactly when their sets of nonzero slice labels agree. Isomorphisms preserve the set of labels. In the other direction each label is an opposite edge with specified endpoints. Equal label sets identify both neighbor sets and the same matrix units. These are exactly twin vertices after splitting. In particular no combination of weights or rotations can identify a tridiagonal endpoint with an interior vertex in this model.

Group isomorphic components together. The algebra of maps within each group is $M_{d_s}(\mathbb R)$, with $d_s$ the number of copies. A composition of maps starting and ending at one type of component and passing through a nonisomorphic one vanishes. If it were nonzero it would be an invertible scalar after identifying the endpoints. The intermediate component would then have a nonzero idempotent projecting onto a copy of the initial one. Since its only endomorphisms are scalars, this would be an isomorphism. Thus taking within-group diagonal blocks is an algebra map. Its kernel consists of off-group maps and is nilpotent since any sufficiently long chain repeats a group. The quotient is a product of full real matrix algebras, so the kernel is the radical. It follows that the preceding general graph has exactly the specified vertex weights, each present edge has real multiplicity one, and each triangle in the coordinate frame contracts with coefficient one.

## An exact solver using only traces

The [solver](structure_inverse.py) takes the slot dimensions and a dictionary of rational tensor coefficients. The function `factor_graph` returns the maximal rectangular factor, the allowed square sides and the three sets of edge multiplicities under the assumption that every semisimple quotient splits into full matrix algebras over the rationals. It omits the residual trilinear forms. For arbitrary multiplicity the trace on an adjacent pair gives $d_s d_t\dim F_{st}$. The function `recover` specializes this calculation to the promise that the input is a pattern product in rational bases. It recovers all triangles in this case. The consistency checks detect some invalid inputs, including a test with a single flipped sign. They give no general membership certificate.

The solver removes the three kernels by choosing independent slices, then solves the three transfer systems. The following trace operations avoid constructing matrix units in hidden coordinates.

1. On one incident slot compute $G(X,Y)=\operatorname{tr}(XY)$ on a basis of its transfer algebra. The kernel is the radical. Radical terms have zero trace after multiplication inside the algebra, and the trace on each real matrix factor is a positive integer multiple of the ordinary matrix trace, one copy per incident neighbor of a representative vertex. This pairing is nondegenerate on the quotient.
2. Solve $\operatorname{tr}(Z[X,Y])=0$ for all basis pairs. By cyclicity this means $[Z,X]$ is radical for all $X$. Discard dependent solutions modulo the trace kernel. This gives lifts of a basis of the center **of the quotient**. Using the center before removing the radical can merge distinct vertices.
3. Choose a linear combination separating the $g$ classes. Weights $(1,t,\ldots,t^{g-1})$ encounter at most $(g-1)\binom g2$ exceptional values. In the coordinate frame the lift is scalar on each diagonal class modulo radical. Its eigenvalues are these scalars, since subtracting a nonexceptional spectral parameter gives a unit exactly when the quotient is a unit. The search stops at $g$ distinct eigenvalues. Apply the same Lagrange polynomials to both incident operators. The resulting representatives $P_s$ agree with the class projectors modulo radical.
4. The rank of the matrix $[\operatorname{tr}(P_s X_i X_j)]_{ij}$ is $d_s^2$. On a slot shared by adjacent types, $\operatorname{tr}(P_s P_t)$ is zero or $d_s d_t$, recording the edge. Either representative can be replaced by the true coordinate projector because its error is nilpotent and commutes with the other type's operator. A commuting product with a nilpotent has zero trace.

For dense rectangular inputs the three concise slot dimensions alone suffice. Calling these $u,v,w$ in order, the row, inner and column sizes are $\sqrt{uw/v},\sqrt{uv/w},\sqrt{vw/u}$. The transfers give a single class on each layer with exactly these weights. The dimension shortcut assumes density.

### A logarithmic observation of the graph

There is a second way to read the edges once the central directions are known. On each shared slot consider the positive trace response for positive parameters $x_s,y_t$
$$
 Z(x,y)=\operatorname{tr}\left[\left(\sum_s x_s P_s\right)
                        \left(\sum_t y_t P_t\right)\right]
       =\sum_{s\sim t} d_s d_t x_s y_t .
$$
The equality follows from the trace calculation even with nonprojector lifts. The positive logarithmic limit of the graph of this polynomial is explicit. Set $x_s=e^{L a_s}$ and $y_t=e^{L b_t}$. Then
$$
 \lim_{L\to\infty}L^{-1}\log Z=\max_{s\sim t}(a_s+b_t).
$$
Indeed the largest exponential bounds the sum below, and the total coefficient sum times that exponential bounds it above. Taking $a,b$ to be unit indicators of a specified pair gives slope two precisely for an edge. Its leading coefficient $\lim e^{-2L}Z$ is then the edge dimension. Thus one can recover incidence from slopes alone. Multiplicities require the leading coefficients or the trace ranks. This logarithmic limit probes each central direction separately. The earlier [packet amoeba](order-three-inverse.md#what-the-amoeba-remembers) tracks diameters and masses while forgetting the locations of the packets, so it provides different observations.

## What changes with the two inputs?

Assume square order $n\ge3$, independent allowed entries, and all output entries requested. Indices start at one. For a tridiagonal left input $|i-h|\le1$. With an upper triangular right input $h\le j$, so the reachable outputs satisfy $i\le j+1$. The $(n-1)(n-2)/2$ remaining output tests span a kernel. Every link is connected in the three examples. An inner link is complete bipartite. In the upper case each row link contains the common final column, and consecutive inner indices of a column link have overlapping row neighborhoods. The dense cases follow by the same connectivity test.

| Inputs | Class sizes in the three layers | Number of scalar paths | Role-preserving symmetry | Largest dense coordinate square |
|---|---|---:|---|---:|
| Dense × dense | $(n),(n),(n)$ | $n^3$ | $S_n^3$ | $n$ |
| Tridiagonal × dense | $1^n,1^n,(n)$ | $n(3n-2)$ | $C_2\times S_n$ | 2 |
| Tridiagonal × upper triangular | $1^n,1^n,1^n$ | $(n+1)(3n-2)/2$ | trivial | 2 |

Here $1^n$ means $n$ classes of size one. The maximum permutation group with roles fixed is the independent permutation group of the three layers. It acts transitively on all possible triples, so only the full nonempty support has this whole group. More generally, each twin class permits arbitrary internal permutations and every weight-preserving symmetry of the quotient lifts to the expanded graph. For the tridiagonal mask the row pairs with exactly two common neighbors recover a path. Its reversal remains possible with a dense right input. The distinct right row and column degrees of the upper triangular mask fix every position. [Proof, small orders and exact packing counts](structured-cubes.md)

**Which size is being recovered?** A dense order-six tensor admits uniform square factors of sides 1, 2, 3 and 6. The tensor cannot reveal which one a programmer used. A scalar tridiagonal pattern at $n\ge3$ forces the greatest uniform square factor to be 1, yet contains genuine dense side-two subproducts. These are independent properties. A coordinate subproduct on row, inner and column sets $I,H,J$ exists exactly when $I\times H\times J\subseteq\mathcal P$. For the largest square it suffices to enumerate class subsets, sum their weights on each layer, and maximize the minimum of those three totals over complete boxes. Completing each touched twin class preserves the box, and trimming larger sets gives a square. Splitting vertices with disconnected links also preserves this maximum, since a box uses a connected subgraph at each participating vertex.

For a block-tridiagonal left matrix of outer order $k\ge3$ with unrestricted dense $b$-by-$b$ blocks and a block-upper-triangular right matrix with the same partition, the three layers each have $k$ classes of size $b$. The inverse recovers the coarsest pattern and maximal uniform side $b$, hence $k$. With a dense right input the column layer collapses to one class of weight $kb$. Its internal division into groups of size $b$ is compatible with the given equal-block convention. No particular column partition is distinguished. More generally the positive divisors of the greatest side give all possible common uniform refinements, while a rectangular factor can choose the three divisors independently.

## From the index graph to a circuit

The index graph records which scalar terms belong to the operation in its recovered coordinate model. The potential-difference graphs of a circuit record linear measurements used by that algorithm. There can be several choices even at a common optimum. The [minimum-mass and concentration theorem](structured-concentration.md) identifies every admissible product-vector box directly from the continuous equality conditions in the original Frobenius metric. It also gives examples of inequivalent minimizing measurement supports. An arbitrary nonorthogonal change of the presented coordinates requires transporting the metric to preserve that norm-based objective. The zero sets used for structural recovery are independent of the metric.

A concrete selection rule uses the separated power cost $\sum w^p$, with $w$ the product of the three Frobenius norms of a term. Permit single classical paths and the [displayed seven-product circuit](structured_cubes.py) on disjoint coordinate cubes. The latter has one term of weight $2\sqrt2$ and six of weight 2. The cost for $m$ cubes on $N$ paths is
$$
                  N+m\,[ (2\sqrt2)^p+6\,2^p-8 ] .
$$
The bracket increases strictly from $-1$ at $p=0$ and vanishes at $p\approx0.17947835$. Below its unique zero the optimizer uses a maximum packing. Above it the optimizer uses single paths. At equality every packing ties. The balanced seven-term orbit has a different crossing, detailed in [the concentration note](structured-concentration.md). For the displayed stencil the [three measurement graphs](structured-cubes.md#can-the-measured-channels-be-edges-of-a-graph) use copies of a five-vertex graph and explicit edges for the residual entries. For $n=4$ the tridiagonal × dense case admits four independent replacements, giving 36 products from 40. The upper triangular right input admits one, giving 24 from 25. This optimality is within the indicated tile policy. General bilinear rank and machine-dependent throughput require their own objectives.

Given the actual measurements of a circuit, a second [inverse algorithm](measurement-inverse.md) reconstructs vertex potentials by testing for compatible paths and edge scales on a spanning tree. It can certify failure as well. It accepts the thirteen tetrahedral directions at order three and rejects the twenty directions of the published 23-product circuit. It uses the measurements themselves, without a supplied graph. The structural inverse works earlier, when only the first moment of all products is known.

For example, applying the graph inverse to the packed order-three circuits gives the following sizes. Each entry counts vertices including the common ground, then distinct undirected edges after grouping repeated directions. The output slot uses only reachable entries.

| Inputs | Left measurements | Right measurements | Output measurements |
|---|---:|---:|---:|
| Tridiagonal × dense | 8 vertices, 12 edges | 10 vertices, 13 edges | 10 vertices, 13 edges |
| Tridiagonal × upper triangular | 8 vertices, 11 edges | 7 vertices, 10 edges | 9 vertices, 11 edges |

Even the left measurement graph changes while the left mask stays fixed. A left entry that also occurs in an uncovered path requires its coordinate read in addition to the tile measurements. Which reads survive depends on the right mask.

### Putting the inverse and the cost together

For any collection of available square circuits, consider a partition of the recovered paths into disjoint complete squares and leftover singletons. Allow any square side admitted by the graph. If the value of a circuit $K$ on a side-$s$ square is $C(K)$, its saving is $s^3-C(K)$ in units where a single path costs one. Maximizing total saving over disjoint choices recovers the algorithmic block sizes **under that policy**. This is a weighted set packing problem. It is exact for additive prices charged independently per tile, including a separated power sum on uncombined gates. The structural factor theorem requires no price choice. On small recovered graphs the function `select_tiles` enumerates candidate squares and branches on whether to use each one. Its exact search can take exponential time. It returns a minimizing plan in the recovered labeling, with singletons implicit. At a tie the minimizing packing need not be unique.

As an example, take scalar-product count and a library containing scalar multiplication, Strassen and the [23-product order-three circuit](order-three-dictionary.md). For dense order three the algorithm selects side three. Any two candidate side-two cubes intersect, since any two two-element subsets of a three-element axis meet. A single replacement costs 26 products, while the full cube costs 23. With a tridiagonal left input the largest admissible side is two. At the same order the selected cost becomes 20 for a dense right input and 13 for an upper triangular one. The candidate library stays fixed in all three comparisons. The 23-product circuit has a [non-graphic measurement configuration](two-orbit-residuals.md#can-edge-potentials-recover-the-given-algorithm), while the two structured constructions admit free-potential graphs. Thus the most symmetric input support can select a circuit whose measurements go beyond edge differences.

## Testing the recovered multiplication

With **both factors tridiagonal**, an inner link is complete bipartite.
At row $i$ all adjacent inner indices can reach column $i$, and the
column argument is identical. All links are connected. Rows with two
common inner neighbors are consecutive for $q\ge3$. Their path names
the rows up to reversal, after which the distinct row neighborhoods
name the inner indices and their neighborhoods name the columns.
Only simultaneous reversal remains. The output test space has
$(q-2)(q-3)$ inactive coordinates. At order four the 26 paths admit
two substitutions, matching the 24 products of tridiagonal times upper
triangular with a different pattern.

The [two-method experiments](paired-products.html) start after the
coordinate system is known. With ten blocks on a side the tridiagonal
left factor gives 280, 154 or 80 paths as the right factor changes
from general to upper triangular to tridiagonal. The
[packing rule](structured-cubes.md) reduces these to 255, 144 and 75.
The HS2 control sees the same zero blocks. The path control also skips
every forbidden product. The [dense tests](paired-products.csv) include
separate comparisons of the 23- and 25-product formulas against a single
Strassen level on M5 and CUDA.

## Reproduction

The [exact checker](check_structure.py) relabels the active edges and applies independent integer shears to all three spaces. The decoder receives only the three slot dimensions and sparse rational coefficients. The checker compares every recovered triangle and weight up to independent permutations. It also verifies the tied symmetric example at orders two through five and runs the tile selector on the decoded graphs. It includes full output spaces with hidden kernels, two presentations of a split link, and a six-by-six example with hidden block side two. For each of the three tridiagonal-left masks at orders three and four, the checker assembles gates in the newly recovered labeling and reconstructs a graph from each list of measured forms. The [circuit checker](structured_cubes.py) expands each signed product and verifies each potential difference in all slots for orders two through nine. From the repository root, use Python with SymPy for the first command. The second and third use the standard library.

~~~sh
python3 -B matrix-multiplication/networks/check_structure.py
python3 -B -S matrix-multiplication/networks/structured_cubes.py
python3 -B -S matrix-multiplication/networks/measurement_inverse.py
~~~
