# Which energy should be concentrated?

These are two different continuous models. In one we can see a spatial network emerge. In the other we can tell when a continuous energy forces a multiplication algorithm to break a symmetry. The link between the two is incomplete.

## An example with no prescribed edges

Take distinct unit vectors $u_i$ in a real Euclidean space, and $c_i>0$ with $\sum_i c_i u_i=0$. At the point $u_i$ on the unit sphere apply the vector load $c_i u_i$. Among matrix-valued measures $J$ in the closed unit ball impose

$$
 \int D\phi:dJ=\sum_i c_i\,u_i\cdot\phi(u_i)
$$

for every smooth vector field $\phi$. The colon denotes the Frobenius pairing. Use the nuclear norm, the sum of singular values, to measure the total variation $\mu$ of $J$. This is a vector version of the divergence formulation of transport. See [Ciosmak](https://arxiv.org/abs/2109.06588) for the general framework.

Put $S=\sum c_i$. Testing with $\phi(x)=x$ proves $\mu(\Omega)\ge S$. A star attains this. On the segment from the origin to $u_i$ put the matrix $c_i u_i u_i^T$ per unit length. Integrating along segments gives the prescribed loads since the central terms sum to zero.

There is another solution. On each chord from $u_j$ to $u_i$ put

$$
 \frac{c_i c_j}{S}\frac{(u_i-u_j)(u_i-u_j)^T}{|u_i-u_j|}
$$

per unit length. At $u_i$ the vector sum of the endpoint currents is $c_i u_i$. The mass is again $S$ by the same identity test, since each density is positive semidefinite. The complete graph and star can be very different spatially. For an equilateral triangle of unit radii and unit loads the two second moments are $3/2$ and $1$ respectively.

### Where the material goes

All primary minimizers have $dJ=M\,d\mu$ with $M$ positive semidefinite and $\mathrm{tr}(M)=1$ almost everywhere. This follows from equality of trace and nuclear norm, by singular value decomposition. They also have the same barycenter, the origin. Test with $\phi(x)=(a\cdot x)x-|x|^2a/2$. Its symmetric derivative is $(a\cdot x)I$, and the boundary pairing vanishes by balance.

Among these minimizers, the unique one minimizing the second moment is the radial star. In fact it minimizes the integral of any increasing radial cost. For a smooth nondecreasing $f$ use

$$
 g(r)=\int_0^1 f(sr)\,ds,\qquad \phi(x)=x g(|x|).
$$

The radial eigenvalue of its derivative is $f(r)$ and the other eigenvalues are $g(r)\le f(r)$. The derivative is continuous at zero and can be tested by smooth approximation. Hence

$$
 \int f(|x|)\,d\mu\ \ge\ S\int_0^1 f(r)\,dr .
$$

Increasing approximations of a step give $\mu\{|x|>r\}\ge S(1-r)$ for $0\le r\le1$. The star attains equality at every radius.

There is also a quantitative statement. Write $\Delta=\int |x|^2\,d\mu-S/3$. The same test with $f(r)=r^2$ gives

$$
 \Delta=\frac23\int x^T(I-M)x\,d\mu .
$$

For a scalar Lipschitz function $h$ let $H(x)=\int_0^1 h(sx)\,ds$. First take smooth $h$. Test with $xH(x)$ and use $H+x\cdot\nabla H=h$ to get

$$
 \int h\,d(\mu-\mu_{\rm star})
 =\int \nabla H\cdot(I-M)x\,d\mu.
$$

Since $\|\nabla H\|\le\mathrm{Lip}(h)/2$ and $0\le I-M\le I$, the absolute value is at most $\mathrm{Lip}(h)\sqrt{3S\Delta/8}$. Smooth approximation gives the Lipschitz case. At zero gap this fixes the entire mass measure and forces $M$ to be the radial projector off the origin. The star has no central atom. This proves uniqueness. Taking $h$ to be distance to the union of the radial segments bounds the average displacement from the channels when the gap is small.

The caveat is in the first sentence of the model. The load directions already point radially. The matrix multiplication tensor did not select these directions or the ball. Even the signed weights of a fast circuit need an additional argument. This example answers a geometric question about concentration. It leaves open the choice of intrinsic boundary data.

## An energy on the multiplication problem itself

Take the finite right measurements in the [operator formulation](channels.md), and let $F_e$ be any feasible currents. The energy

$$
 \mathcal E_p(F)=\sum_e\sum_j \sigma_j(F_e)^p,\qquad p>0
$$

interpolates between the quadratic energy at $p=2$ and the exact product count as $p$ decreases to zero for each fixed flow. The singular values are taken in the usual Euclidean matrix coordinates. This choice of metric matters. Fix the scaling of each measurement before making comparisons. For every $p>0$ a minimum exists since this is a continuous coercive function on a nonempty closed affine set.

Rotate the left rows by any orthogonal matrix $U$. The transformed current is $A\mapsto U^{-1}F_e(UA)$. The response and energy are unchanged. Invariance under all such changes forces each column block to be scalar by sign flips and permutations, so $F_e=R_{C_e}$. For $p=2$ strict convexity gives a unique minimizer. It is invariant and needs at least $mn^2$ products. More generally, any convex objective with this symmetry has an invariant minimizer whenever a minimum exists, by averaging. Convexity alone does not exclude other minimizers.

### A rigorous separation on the seven edges

Fix the seven unscaled differences in the two-by-two example of the working notes. For an invariant flow we have $B=\sum b_e(B) C_e$. Vectorize this identity into a product of a four-by-seven and a seven-by-four matrix. Cauchy–Binet expresses 1 as a sum of products of maximal minors. The measurement minors are zero or of absolute value one. Indeed these are incidence matrices with one vertex grounded, in coordinates $b,v_1,v_{12},v_{21}$ related to entries by a determinant of absolute value one. A tree has determinant of absolute value one by removing leaves, and a cycle makes a dependence.

There are 20 trees. Eight use the common edge and choose one edge on each of the three paths. Twelve use both edges of one path and one on each of the others. Therefore some tree has $\prod_{e\in T}\|C_e\|_F\ge 1/20$ by the determinant bound by column norms. Each singular value of $C_e$ occurs twice in the right multiplication. For $0<p\le2$, comparison with the Euclidean norm followed by the arithmetic-geometric mean inequality gives

$$
 \mathcal E_p(F)\ge 2\sum_{e\in T}\|C_e\|_F^p
 \ge 8\cdot20^{-p/4}.
$$

The seven rank-one currents constructed in the notes have singular values $2,2,2,\sqrt2,\sqrt2,\sqrt2,\sqrt2$. This follows immediately from the norms of the three idempotents, their complements and the corresponding $Z_i$, together with the norm of the trace channel. At $p=1/10$ their energy is about $7.35638$, below the invariant lower bound $7.42274$. The first expression is increasing in $p$ and the lower bound decreases. Thus **every minimizer breaks the row symmetry for $0<p\le1/10$**. The location of the transition remains open. This argument does not imply that the minimizers are exactly Strassen circuits.

### What the limit can justify

On a fixed compact feasible set, any accumulation point as $p$ goes to zero of global minimizers minimizes the product count there. Along a convergent subsequence each singular value positive in the limit contributes a term tending to one. This gives the lower bound. Comparing with any fixed feasible flow gives the matching upper bound. For example one can bound the sum of squared norms of the currents, allowing all flows below a chosen amplification budget. If it includes a minimum-rank flow the limiting count is globally optimal. Without compactness the fixed-flow limit alone gives no such conclusion.

The unresolved step is how to derive the permitted directions from the tensor, and how to identify useful branches of this nonconvex problem without putting the desired circuit in the boundary conditions. The example isolates one reason to study the loss of symmetry. It supplies no evidence that scalar diffusion by itself discovers fast multiplication.
