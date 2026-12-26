# Recovering a multiplication formula from a continuous distribution

**Does the formula save time?** At order 3,072 the tetrahedron uses
25 products of side 1,024, while one Strassen level uses seven of side
1,536. Counting leaf multiplications gives $25/27$ and $7/8$ of the
dense count. The tetrahedron lost all 16 paired rounds on each device.
The 23-product dictionary formula saves $5/189$ of the Strassen
multiplications but won one round on M5 and none on CUDA.
[Inspect both clocks](paired-products.html) · [M5 records](dense-pairs-m5.json) ·
[CUDA records](dense-pairs-a6000.json)


For square multiplication of order $n$, the datum is $T_n(A,B,C)=\operatorname{tr}(ABC)$. A term $w\,a(A)b(B)c(C)$ prescribes one product of a left and a right linear form. Reading the coefficients of $C$ gives its contribution to $AB$. We use real coefficients and Euclidean index spaces.

At order two the seven-product algorithms are classified, so the full continuum theory has an external test for both product count and directions. At order three the analogous identification is precisely the difficult part. There are already several constructions in T-two at this size. The nine-label grid packs the 27 classical block monomials. A simplex gives 25 bilinear products. The archive also verifies a published formula with 23. These numbers answer different questions. [Continuum model](continuum.md) · [Nine-label grid](../beyond-six.md) · [Published 23-product constructions](https://arxiv.org/abs/1801.00843)

For a trilinear form whose index sizes and masks are themselves hidden, the [structural inverse](structure.md) recovers the uniform matrix factors and the graph of active coordinates. Its examples include a tridiagonal left input with either a dense or an upper triangular right input.

## A continuous inverse with no prescribed points or graph

Choose one probability distribution $\rho$ on the index space $\mathbb R^n$. Require only
$$
                   \mathbb E X=0,\qquad \mathbb E XX^T=I.
$$
For any such law with finite third absolute moment, these two moment identities reproduce the multiplication tensor. Each independent draw can occur at most three times in the integrand. Every finite-energy law used below meets the integrability condition. For independent draws $X,Y,Z$, expansion gives
$$
\operatorname{tr}(ABC)=\operatorname{tr}(A)\operatorname{tr}(B)\operatorname{tr}(C)
+\mathbb E[(X^TA(Y-X))(Y^TB(Z-Y))(Z^TC(X-Z))].
$$
The product of the three forward terms contracts three identity covariances. The product of the three backward terms contributes minus the product of traces. Each other monomial contains an independent vector to the first power. This is the simplex identity used by Grochow and Moore. Here the support and even its cardinality are unknown. We select them by minimizing a continuous interaction on the index space. [Grochow and Moore](https://arxiv.org/abs/1708.09398) · [Earlier derivation in T-two](../translated-differences.md)

Why use the sixth power? It controls the coefficient growth of the displayed multiplication identity. Before combining coincident products, the total peripheral mass in Frobenius norms is the expectation of
$$
  \|X\|\|Y\|\|Z\|\,\|X-Y\|\|Y-Z\|\|Z-X\|.
$$
By Cauchy–Schwarz the three vertex norms contribute a factor $(\mathbb E\|X\|^2\|Y\|^2\|Z\|^2)^{1/2}=n^{3/2}$. Hölder's inequality on the three remaining squared edge lengths gives the upper bound $n^{3/2}(\mathbb E\|X-Y\|^6)^{1/2}$. Minimizing this bound supplies a potential directly from the multiplication formula. Equality of the bound with the actual coefficient mass is unnecessary.

**For every $q>4$, minimize $\mathbb E\|X-Y\|^q$ over all centered isotropic probability distributions. The only minimizers are uniform distributions on centered regular simplices, up to orthogonal changes of basis.** There is no spherical support constraint. The minimum is
$$
                 \frac{n}{n+1}\,[2(n+1)]^{q/2}.
$$

To see why points appear, put $U=\|X-Y\|^2$, $s=q/2$, and $a=2(n+1)$. It suffices to consider finite energy. Jensen's inequality conditional on $X$ then gives a finite $q$th moment of $X$. Independence gives
$$
 \mathbb E U=2n,\qquad
 \mathbb E U^2=2\mathbb E\|X\|^4+2n^2+4n
              =a\,\mathbb E U+2\operatorname{Var}(\|X\|^2).
$$
Weight the law of $U$ by $U/\mathbb E U$. Under this probability measure the mean is at least $a$. Strict convexity of $u^{s-1}$ yields $\mathbb E U^s\ge 2n a^{s-1}$. Equality requires $\|X\|^2=n$ almost surely and $U=a$ on every pair with $U>0$, almost surely. By continuity these pairwise conditions extend to the support. Distinct support points therefore have inner product $-1$. For any $k$ of them the Gram matrix is $(n+1)I_k-\mathbf1\mathbf1^T$. Positivity gives $k\le n+1$. Centering and full covariance require $k\ge n+1$. At equality the all-ones vector spans the Gram kernel, forcing uniform probabilities. The regular simplex attains the bound.

**The sixth-power excess gives a concentration estimate.** Precisely,
$$
 \mathbb E U^3-2na^2 =
 \mathbb E[U(U-a)^2]+4a\operatorname{Var}(\|X\|^2).
$$
For an excess $\Delta$, the probability of $U\ge\eta$ and $|U-a|\ge\eta$ is at most $\Delta/\eta^3$. Thus near-optimal sampling laws concentrate their radii and their non-negligible pair distances. Any sequence with excess tending to zero has a subsequence converging weakly to a regular simplex law. Bounded sixth moments give tightness and preserve covariance in the limit. Lower semicontinuity and the equality characterization finish the argument. At fourth power the energy only fixes the radius, and many isotropic laws on the sphere attain it.

**Reading off the algorithm.** At the minimum, let the derived points be $x_1,\ldots,x_{n+1}$ and set $b_{ij}(A)=x_i^TA(x_j-x_i)/(n+1)$. The expectation becomes a sum over ordered triples of distinct points. Every repeated index kills a difference. Including the trace product gives $1+(n+1)n(n-1)=n^3-n+1$ terms. At order three the minimizer is the tetrahedron. It gives 25 products and thirteen distinct right measurements. Their minimal linear dependencies recover four paths of length three sharing a shortcut. For these directions even arbitrary linear currents require 25 products. The existing [integer circuit generator](../translated_differences.py) implements the resulting formula from $n$ alone, in the basis of differences from the final vertex. The choice of one shared sampling law and the pair interaction specifies the continuous model. Optimizing over arbitrary distributions of products is a larger inverse problem. [Incidence, proof of the cost, and exact check](order-three-cubature.md)

## What the amoeba remembers

A **packet** is a group of nearby unit simple tensors in the full space of elementary products. Group a positive representation of $T_n$ with at most $D=n^6$ atoms into $k$ nonempty packets of diameter at most $d$. Bound their masses above by $m_i$. The logarithmic limit set $\mathcal L_k$ records finite subsequential limits of
$$
                  p\log(d,m_1,\ldots,m_k),\qquad p\downarrow0 .
$$
These are the real logarithmic limit sets called non-Archimedean amoebas. The positive orientation convention treats $u$ and $-u$ as distinct atoms. The mass coordinates are upper bounds. [Definitions and variational formula](resolution-limit.md) · [Alessandrini on real logarithmic limit sets](https://arxiv.org/abs/0707.0845)

**The complete two-packet slice.** For every $n\ge3$ and $\lambda>0$,
$$
 \{(y_1,y_2):(-\lambda,y_1,y_2)\in\mathcal L_2\}
                  =[3\lambda,\infty)\times[3\lambda,\infty).
$$
In fact both actual masses of any such representation of diameter $d$ must be at least $c_n d^{-3}$ for all small $d$. Here is a finite-scale argument.

* Project the three factors orthogonally off subspaces of dimensions $2,1,1$. The norm of the resulting $T_n$ is uniformly bounded below by some $b_n>0$. Indeed the surviving first space has dimension $n^2-2$ and contains a matrix $A$ of rank at least two. A space of matrices of rank at most one has dimension at most $n$, since two rank-one matrices in it must share a left or right factor and the same side is forced throughout. The slice $\operatorname{tr}(ABC)$ then has rank at least $2n$ on the full other spaces and loses at most two under hyperplane restrictions. Compactness of the Grassmannians gives the uniform bound.
* In each packet orient the three unit factors towards those of an anchor atom. Their individual diameters are $O(d)$, since their inner products multiply to the inner product of their unit tensors. Let $P_i$ denote the product of the three packet averages and $M_i$ the actual mass. The packet's tensor is $M_iP_i+O(M_i d^2)$ because the average first-order fluctuations vanish. Every mean factor has norm $1-O(d^2)$.
* Order $M=M_1\ge M_2$. As $d\to0$ both masses diverge uniformly over representations. Otherwise a subsequence with bounded masses would give a tensor of rank at most two by compactness. Boundedness of the smaller mass implies boundedness of the larger by the triangle inequality, since the norm of each packet's tensor is at least $(1-O(d^2))M_i$. The same inequality gives $M_2/M\to1$.
* In each mode the sine of the angle between the two mean lines is $O(M^{-1}+d^2)$. Indeed projecting the equation $T_n=M_1P_1+M_2P_2+O(Md^2)$ off the first mean line in that mode kills $P_1$. Now project off **both** mean lines in the first mode, filling to dimension two if necessary. In the other two modes project off the first packet's mean lines alone. Every projected atom has first factor of norm $O(d)$ and both other factors of norm $O(d+M^{-1})$. Thus
$$
       b_n\le C_n M d(d+M^{-1})^2
                \le C'_n(Md^3+d^2+d/M).
$$
This forces $M_1,M_2\ge c_n d^{-3}$. Taking logarithms gives both lower faces of the slice.
* For attainment take any unit simple pole $a\otimes b\otimes c$. Expand each monomial $x\otimes y\otimes z$ of $T_n$ by the centered three-variable difference of $(a+\alpha h x)\otimes(b+\beta h y)\otimes(c+\gamma h z)$, with coefficient $\alpha\beta\gamma/(8h^3)$ for $\alpha,\beta,\gamma=\pm1$. Normalize the atoms and absorb their signs into their directions. There are at most $8n^3\le D$ terms in two antipodal packets of diameter $O(h)$ and mass $O(h^{-3})$. Choosing $h$ proportional to $d$ sufficiently small attains the corner. Enlarging the two mass caps independently fills the upper quadrant.

At order three one can also minimize over **all packet counts**. In the single-radius model set $r=\lim\varepsilon^{-p}$. The exact limiting value is $2r^3$ for $1\le r\le r_*$, where $2r_*^3-3r_*^2=3$ and $r_*\approx1.91082008$. In the strict interior the only finite minimizing profile is $(-\log r,3\log r,3\log r)$. Every pole is attainable. The projected third central moments inside the packets must reproduce a nonzero restriction of $T_3$. Knowing the optimal exponents alone therefore cannot identify any individual multiplication circuit. [Proof for arbitrary packet counts](order-three-resolution.md)

**How to distinguish an exact algorithm in this geometry.** The first $k$ for which $(-\lambda,0,\ldots,0)\in\mathcal L_k$ is exactly the real tensor rank of $T_n$, for any fixed $\lambda>0$. An exact shortest formula gives singleton packets of fixed mass. Conversely a flat mass profile has total cap $H=\exp(o(1/p))$ up to bounded factors. Replacing each packet by its mass at an anchor changes the tensor by at most $dH=\exp((-\lambda+o(1))/p)$. If $k$ is below exact rank, the distance from $T_n$ to $k$ terms of total mass at most $H$ is at least $c(1+H)^{-K}$ for some fixed $c,K>0$. This follows by compactness at bounded mass and the semialgebraic power estimate in the [selection proof](continuum.md). An exponentially small error contradicts this bound. The flat-slice criterion characterizes the desired count, including when coefficients in approximations can diverge. Computing its first feasible $k$ for unrestricted order three remains open here.

## Reading the results together

| Data supplied | Recovered information at order three |
|---|---|
| The multiplication identity, one centered isotropic law, and a pair-distance potential | All global minimizers of that model and their 25 products, up to an orthogonal frame |
| The tensor and the unrestricted one-radius scan objective | The exact coarse interval above, two mass exponents, and a necessary third central moment |
| The entire spatial scan of a finite atomic solution | Individual directions, weights and hence products by moment inversion, including overlapping scan balls. [Decoder](scan-inverse.md) |
| A set of 24 normalized candidate forms in each slot | The unique signed minimum of the coefficient one-norm recovers all 23 published triples from 13,824 candidates. Twenty directions were taken from the known circuit. [Exact dual certificate and independent LP](order-three-dictionary.md) |
| Exactly the twenty distinct right directions of the 23-product circuit, all active | The optimum cost is 23 with arbitrary left and output forms. A rank-two quotient with four directions excludes every free graph of potential differences for this support. [Proof and two-orbit replacement bounds](two-orbit-residuals.md) |
| The tensor alone and T-two's multiscale scan plus its mass penalty | The general selection theorem picks shortest, least-growth formulas in the small-$p$ limit. An explicit global minimizing order-three support for this functional has yet to be derived. [Selection theorem](continuum.md) |

A further comparison in the actual Frobenius metric proves a gap between low-mass classical solutions and faster branches of the separated objective. It also gives a finite $p$ at which an exact order-three witness beats the classical formula for the multiscale objective. [Power and mass bounds](order-three-power.md)

## Where the rest of T-two enters

The principal papers and implementations solve different stages of the same calculation. The following links trace the assumptions that matter for the inverse.

* **Sections and translations.** Fourier decomposition compresses the circulant case. In the dense case the direct separated construction still pays for the middle index. Two four-point orbits can produce one genuine quadratic relation at a special divisor class. The archived 23-product order-three example contains none of those orbit pairs. Its order-four counterpart contains two. [Translation modes](../translation-modes.md) · [Two-orbit interpolation](../two-orbit-interpolation.md)
* **Filters and resistor networks.** A zero-sum weight vector removes two dimensions through harmonicity and constant shifts. A prescribed local pairing is realizable in the quotient precisely under a matrix rank bound. Star conductances choose numerical conditioning. These inverse results concern a local bilinear filter. [Harmonic manuscript](../../manuscript/harmonic.tex) · [Network experiments](README.md)
* **Global channels.** Fixing the right input gives the operator $A\mapsto AB$. A channel costs the rank of its response. Isotropic scalar diffusion keeps all channels in the space of right multiplications, whereas a saving needs circulation outside that space. A common trace pencil selects spectral nodes, giving 25 products at order three. In the separate spatial transport model a secondary moment picks the radial star among flows of equal primary cost. [Operator currents](channels.md) · [Concentration](concentration.md)
* **Grids, costs and kernels.** Centered or signed evaluations pack independent products and cancel mixed terms. The six-label cycle, nine-label packing, shared paths and cyclic LITA schedules have different supports. Arithmetic recurrences account for additions and stopping depth. Actual Metal and CUDA comparisons depend on the live buffers, leaf sizes, and data movement. These are additional objectives once a decomposition has been recovered. [Principal paper](../../manuscript/labels.pdf) · [Technical reference](../../manuscript/balanced-products.pdf) · [Arithmetic and GPU history](../../RESEARCH.md)
* **Gram products.** For $AA^T$ the grouped currents are skew matrices, with half their rank as the exact price in general products. The column-symmetry obstruction at 17 and the wedge test on the compact 18-term span show how symmetries and fixed spans constrain an inverse search. The target tensor differs from unrestricted $AB$. [Gram research and checks](../../gram/README.md)
