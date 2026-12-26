# What would make a multiplication algorithm condense?

Research notes, 25 December 2026. [Work through the two-by-two limit](resolution-limit.md) · [Interactive diagram](resolution.html) · [Exact checks](continuum.py)

There is a danger in drawing a beautiful network for multiplication. If we chose its terminals and the directions of its wires, we may have put the algorithm in the picture ourselves.

Here we give the problem the multiplication tensor and Euclidean structures on its three spaces. We give it no terminals, trace direction, number of products, preferred basis, graph or list of candidate measurements. **The unknown is a positive distribution of material on all elementary products.** Both orientations of a product are points of this space. We will see how much that convention matters.

Two things happen.

* We can make a continuous minimum select exactly the least number of real products. One choice of energy works for every finite real tensor, even if the tensor can be approximated with fewer terms. At the next order it selects the smallest total coefficient growth among shortest algorithms. It is an existence and selection theorem. Finding a global minimum is still hard.
* If we look at the distribution at only one resolution, the same two-by-two multiplication tensor can have a limiting minimum anywhere between 2 and 7. There is an exact formula. Two apparent channels can carry any number of products by hiding cancellations. This gives a test for whether we have really found an algorithm.

## 1. What is intrinsic here?

Write $T(A,B,C)=\mathrm{tr}(ABC)$ for square multiplication. Taking coefficients of the formal third matrix returns the entries of $AB$ in transposed order. Everything below also makes sense directly on any nonzero real tensor $T\in V=V_1\otimes V_2\otimes V_3$ with Euclidean factors. Let $D=\dim V$.

Take the compact set

$$
 X=\{a\otimes b\otimes c:\|a\|=\|b\|=\|c\|=1\}.
$$

A point is the tensor itself, so equivalent placements of a minus sign are identified, but $u$ and $-u$ are distinct. Let $\mu$ be any finite positive Borel measure on $X$. Prescribe just its first moment

$$
                         \int_X u\,d\mu(u)=T.                              \tag{1}
$$

The mass $H=\mu(X)$ records coefficient size. An atom of mass $w$ at $a\otimes b\otimes c$ spends one product on the linear forms $a,b$, then distributes it by $wc$. Conversely any bilinear algorithm produces such a measure. The mass of a term is the product of the three Frobenius norms before normalization. It is invariant under moving scales among the three factors. For unit input norms and independent bounds $\delta$ on the relative perturbations of the products, the triangle inequality gives an absolute output error bound of $\delta H$. This leaves out rounding in the linear maps.

The three vector spaces and (1) are algebraic data. The Euclidean metric is a choice of how to value size and resolution. It is preserved by independent orthogonal changes of coordinates. There is no finite frame singled out by the full continuous symmetry of the tensor. Even the trace of the second input requires choosing an identification of its source and target. This is why the solution will be an orbit.

**Connection with operator currents.** Group atoms by their second projective direction. For one unit representative $b$, the other two factors and the signed masses add to a matrix $F_b$ from the first space to the output. Its rank is the least number of terms needed at $b$ by rank factorization. The equation is precisely $R_B=\sum_b b(B)F_b$ in [the earlier notes](channels.md). At a shortest decomposition every group already has minimal length. The construction is symmetric in the three modes until we choose one in which to inspect the measurements.

For separated atoms the power cost is $\sum w_i^p$. Minimizing over all decompositions gives the $p$th power of the tensor Schatten quasi-norm in [Jiang, Yang and Zhang, Definition 6](https://arxiv.org/abs/1601.01469). At fixed unit $b$ the least power cost is $\sum_j\sigma_j(F_b)^p$ by singular value decomposition and Schatten power subadditivity for $0<p\le1$. Allowing the right directions to vary removes the fixed graph. The measure model below also defines a cost before any atoms are known.

## 2. How to see a channel

For $0<p<1$ and radius $s>0$, scan the ambient space with a ball. Use

$$
 E_{p,s}(\mu)=\frac{1}{|B_s|}\int_V \mu(B_s(x))^p\,dx .                  \tag{2}
$$

This measures the mass in each ball before taking the power. A single atom costs $w^p$ at every resolution. Separated balls add their costs. Overlapping balls can hide part of the cost, because $p<1$. Simply integrating the $p$th power of a density would let a fixed mass in a shrinking region of volume $v$ cost $w^p v^{1-p}\to0$.

**Why material concentrates.** For fixed $s,p$, (2) is weakly continuous on mass-bounded measures. Almost every ball has boundary of zero measure by Fubini, and all centers that matter lie in a common compact set. Also $E_{p,s}\ge H^p$, by $x^p\ge H^{p-1}x$ on $[0,H]$. These facts give a minimum under (1).

The functional is strictly concave. Indeed equal ball masses almost everywhere imply equal measures. Integrate each monomial in the ball center against the ball masses. The highest degree term gives the same monomial moment of the measure times $|B_s|$, the other moments having smaller degrees. Induction and polynomial approximation on $X$ give injectivity. Strict concavity of the scalar power finishes the argument.

Thus **every minimum is atomic, with at most $D$ atoms**. If there were $D+1$ disjoint sets of positive mass, their first moments would be dependent. Rescale the restrictions by $1\pm t c_i$ along a nontrivial dependence, choosing $t$ small. Both measures preserve (1) and average to the original one, contradicting minimality. The same argument applies to strictly increasing concave averages of the scans, with an optional linear mass charge.

This explains why there are points. The bound $D=n^6$ for square multiplication is much too generous to explain fast multiplication by itself.

## 3. A principle that counts the products correctly

Let $R$ be the real tensor rank of $T$, and $H_*$ the least mass among decompositions of length $R$. It is attained by compactness after bounding the mass by that of one such decomposition. Define

$$
 \mathcal G_p(\mu)=
       \sqrt p\,H+\mathcal A_p(\mu),\qquad
 1+\mathcal A_p(\mu)=\left[\int_0^1\frac{p t^{p-1}}{1+E_{p,pt}(\mu)}\,dt\right]^{-1}.    \tag{3}
$$

The radius never exceeds $p$. A fraction $a^p$ of the measurements see radii at most $pa$ for $0<a<1$. The many small radii penalize hidden splittings. The vanishing mass charge limits cancellation. Both terms are specified without $R$, $H_*$ or any knowledge of the support. The shifted harmonic mean has a purpose. For a diffuse measure the arithmetic average can diverge at small radii. Here the integrand after removing the probability density lies in $(0,1]$, so the functional is finite and weakly continuous even there, by dominated convergence.

The harmonic mean of positive $f$ is concave. It equals the infimum of $\int h^2 f$ over $\int h=1$ with respect to our scale probability, by Cauchy–Schwarz with equality for $h$ proportional to $1/f$. It is strictly increasing when $f$ increases on a set of positive measure and never decreases elsewhere. Thus (3) is strictly concave in $\mu$. Since $\mathcal A_p\ge H^p$, a minimum exists and every minimizer has at most $D$ atoms. For these competitors $E_{p,s}\le\sum w_i^p\le D^{1-p}H^p$. In particular, if $H=O(p^{-1/2})$, all their scans lie in a fixed interval $[0,C]$. On that interval, for a constant lower bound $b\le E$ at every scale,

$$
 \mathcal A_p-b=(1+\mathcal A_p)\int_0^1
      \frac{E_{p,pt}-b}{1+E_{p,pt}}\,p t^{p-1}dt.
$$

So the harmonic mean retains at least a fixed fraction of any averaged excess above $b$.

**Selection theorem.** For every fixed nonzero finite real tensor and all sufficiently small $p>0$, every global minimizer of (3) has exactly $R$ atoms. Its mass tends to $H_*$. Moreover

$$
                  \min\mathcal G_p=R+\sqrt p\,H_*+o(\sqrt p).
$$

Every limit measure is a least-growth, shortest algorithm. No equality between rank and border rank is assumed. The threshold for $p$ depends on the tensor.

### Two elementary facts about polynomial constraints

We use [Tarski–Seidenberg projection](https://perso.univ-rennes1.fr/michel.coste/polyens/RASroot.pdf) for sets given by finitely many real polynomial conditions. The unit simple tensors are such a set, by projecting the unit-factor equations. Distances and minima over compact sets of these data are semialgebraic by the same theorem.

A positive semialgebraic function of $x$ on a small right neighborhood of zero is bounded below by $c x^K$ for some $K>0$. To see this, its graph has empty interior. In a finite polynomial sign description at least one nonzero polynomial must vanish at each graph point. Multiply those polynomials and remove powers of the dependent variable. The remaining constant term in that variable is a nonzero polynomial in $x$. When the function is at most one, the other terms have total magnitude bounded by a constant times the function. The lowest power of $x$ in the constant term gives the bound. This proves both estimates we need.

1. The distance from $T$ to sums of at most $R-1$ terms with total mass at most $H$ is at least $c(1+H)^{-K}$. The minimum is positive at every finite $H$ by compactness and the definition of rank. Apply the preceding fact with $x=1/(1+H)$.
2. For an ordered $R$-tuple of weighted atoms on a compact parameter box with positive lower bounds on the weights, a moment error $q\to0$ can be corrected to an exact tuple at distance at most $C q^\theta$, for some $\theta>0$. Indeed minimize the error over tuples in the box at distance at least $x$ from the zero fiber. Unless the assertion is vacuous this gives a positive function for small $x$. Apply the bound and invert. The box can be enlarged first to contain an exact solution. This is the compact semialgebraic error estimate often called the Łojasiewicz inequality.

### First control the total mass

A fixed optimal $R$-term formula gives $\mathcal G_p\le R+\sqrt p\,H_*+O(p)$ for the minimum. Hence a minimizer has $H=O(p^{-1/2})$. At radius $s$, group the at most $D$ atoms by chains of overlapping open balls. A group of mass $M$ costs at least $M^p$ and has diameter at most $2Ds$. Different groups have disjoint scans except for null sets. Moving every group to one of its atoms changes the moment by at most $2DsH$.

Choose a fixed $L>1$ large enough that $p^L H=o(p^{K/2})$. At every $s\le p^L$ at least $R$ groups must have masses $\ge c' p^{K/2}$. Otherwise move them to representatives and delete the light groups. There are at most $D$ groups, so for $c'$ small this contradicts the first distance bound. Thus the scan costs at least $R-O(p|\log p|)$ throughout a fraction $p^{p(L-1)}=1-O(p|\log p|)$ of our scales. The exceptional scales change the mean by at most $O(p|\log p|)$ since the reciprocal is bounded and the scans are uniformly bounded here. Comparison with the upper bound gives

$$
                       H\le H_*+O(\sqrt p\,|\log p|).
$$

This bootstrap is the reason a degeneration with exploding coefficients cannot lower the answer.

### Then exclude even an arbitrarily small extra term

Now $H$ is bounded. At the largest radius $p$, the first distance bound gives $R$ groups of mass bounded below by a fixed positive constant. Choose the $R$ heaviest as main groups. Let their masses be $M_j$. The remaining total mass $\tau$ tends to zero, since finer scales refine the groups and the whole scan average is at least $\sum M_j^p+\tau^p$.

Choose a heaviest atom in each main group as its anchor. Put

$$
             q=\tau+\sum_{\rm main} w_i d_i,
$$

where $d_i$ is the distance to its anchor. Then $q\to0$. Moving the mass to the anchors and dropping the tail gives a tuple with error at most $q$.

By the mean identity with $b=\sum M_j^p$, the averaged scan costs at least $\sum M_j^p+c_0q^p$ with $c_0>0$ independent of small $p$. Here are the details. A nonanchor and its anchor are in different groups as soon as $s<d_i/(2D)$. At those scales splitting raises the group bound by at least $(2-2^p)w_i^p$. Indeed two parts are at least $w_i$ each, and $a^p+b^p-(a+b)^p$ increases in each argument. This occurs for a fraction $(d_i/(2Dp))^p$ of the scales. Use the largest of these lower bounds and $\tau^p$, since $q$ has at most $D+1$ summands. There is no double counting.

Correct the anchor tuple to an exact one by the second estimate. Its $R$ weights stay bounded away from zero. Its scan average is at most the sum of their $p$th powers by subadditivity. Its total cost is at most

$$
              \sum M_j^p+\sqrt p\,H+C'(p+\sqrt p)q^\theta .
$$

For $p<\theta$ sufficiently small and $0<q\le1$ this beats the original cost. Therefore $q=0$. Every minimizer has exactly $R$ atoms. Its mass is at least $H_*$, so the previous upper bound proves the expansion. Compactness and minimal rank exclude loss or coalescence of terms in any limit.

### A test where approximate and exact ranks differ

Let $e,f$ be orthonormal and set

$$
 W=f\otimes e\otimes e+e\otimes f\otimes e+e\otimes e\otimes f.
$$

Its two slices span the matrices with rows $(a,b)$ and $(b,0)$. Their determinant is $-b^2$. The plane contains only one rank-one direction, whereas a two-term formula would span it with two. Thus $W$ has rank three. Yet

$$
 W=\frac{(e+hf)^{\otimes3}-(e-hf)^{\otimes3}}{2h}
           -h^2 f^{\otimes3}.
$$

The first two terms alone approach $W$ with error $h^2$. Their mass grows like $1/h$. This is precisely the case where proving convergence on each fixed finite decomposition would leave a gap. The theorem forces three terms for sufficiently small $p$ despite the availability of these arbitrarily good two-term approximations.

The same selection proof works for any compact semialgebraic dictionary of unit vectors admitting a positive representation of the target, by replacing $R$ with the minimum support size. In particular it covers simple tensors of any finite order. The calculation uses polynomial geometry only to obtain the two power bounds. The threshold is not estimated at a practical scale. The proof uses rank in a comparison, while the functional itself never uses it. The resulting optimization is nonconvex. An exact characterization of its global minima need not yield a fast way of finding them.

There is one further selection. Let $L_*$ be the minimum of $\sum\log w_i$ among length-$R$ algorithms of mass $H_*$. With bounded mass the shortest representations form a compact family up to order, with uniformly positive weights and separated atoms. Otherwise two terms could merge or one vanish in a limit, contradicting rank. The scan is now independent of scale and its uniform expansion is $R+p\sum\log w_i+O(p^2)$. Comparison with an optimizer of $L_*$ and compactness therefore give

$$
             \min\mathcal G_p=R+\sqrt p\,H_*+pL_*+o(p).
$$

Every limit minimizes these three quantities in that order.

## 4. How a graph appears in the smallest nontrivial case

For $T(A,B,C)=\mathrm{tr}(ABC)$ with two-by-two inputs the real rank and border rank are seven. The border statement follows from the [complex lower bound](https://arxiv.org/abs/1305.0779) and the real seven-term construction. We use [de Groote's classification](https://doi.org/10.1016/0304-3975(78)90045-2), also discussed by [Bläser, Christandl and Zuiddam](https://arxiv.org/abs/1705.09652). Up to order and factor scales, all exact seven-term algorithms arise by independent changes of the three underlying two-dimensional bases. Thus we know the solutions of a problem that the measure formulation does not have to assume in advance.

Take three distinct projective lines $u_1,u_2,u_3$ in a plane. Let $P_{ij}$ project onto $u_i$ along $u_j$. One form of the identity is

$$
 T=\mathrm{tr}(A)\mathrm{tr}(B)\mathrm{tr}(C)
   -\sum_{(i,j,k)\in S_3}\mathrm{tr}(P_{ij}A)
                            \mathrm{tr}(P_{jk}B)\mathrm{tr}(P_{ki}C).
$$

It is enough to check the coordinate axes and their sum, since any ordered triple of distinct lines is projectively equivalent. The [exact check](continuum.py) compares all 64 coefficients. See also [the projective geometry of rank decompositions](https://arxiv.org/abs/1610.08364).

**Which triple?** Write the changes as $U^{-1}AV,V^{-1}BW,W^{-1}CU$. The norm product of the central term is at least $2\sqrt2$ by $\|M\|_F^2\ge 2|\det M|$ and cancellation of determinants. Each noncentral term has weight

$$
 \frac1{|\sin\angle(Uu_j,Uu_k)\sin\angle(Vu_k,Vu_i)
                    \sin\angle(Wu_i,Wu_j)|}.
$$

For example, use $P_{ij}=u_i(Ju_j)^T/((Ju_j)^Tu_i)$ with $J$ a quarter turn. The three covectors transform by $U^{-T},V^{-T},W^{-T}$, and $U^{-T}J=JU/\det U$. Multiplying the lengths gives the formula. The three successive gaps modulo $\pi$ in any one plane sum to $\pi$. Concavity of $\log\sin$ makes their sine product largest at gaps $\pi/3$. Every gap occurs twice in the six terms. The geometric mean of their weights is therefore at least $8/(3\sqrt3)$.

The equiangular choice in all three planes attains both bounds with equal peripheral weights. It minimizes the sum of every positive power **within the seven-term orbit** by AM–GM. Equality forces equiangular triples, unique up to orthogonal maps and irrelevant scales. These computations agree with the [coefficient optima of Xie et al.](https://arxiv.org/abs/2609.26077) at powers one and two. For small $p$ the seven atoms of any minimizer of (3) stay separated, by the selection theorem and compactness. Hence the scan is exactly the power sum. The minimum of (3) is then

$$
 (2\sqrt2)^p+6(8/(3\sqrt3))^p
 +\sqrt p\,(2\sqrt2+16/\sqrt3).
$$

**Recovering incidence.** Look at one factor of the seven terms, forgetting scales. In the above coordinates its seven rays are $I$ and the six $P_{ij}$, up to the common trace-pairing convention. In arbitrary coordinates the same linear dependencies remain. The three identities $P_{ij}+P_{ji}=I$ give the only dependent triples. Indeed the three cyclic $P_{ij}-I/2$ form a basis of the traceless matrices, as the coordinate example verifies. In that basis the six representatives are $I/2$ plus or minus three independent vectors.

Thus there is a unique ray lying on all three triangles. Take it as one edge from a reference terminal to a second terminal. Each complementary pair supplies the two edges of another path between the same terminals. This is the linear dependence structure of three triangles sharing an edge. It gives a graph realization with free potentials modulo constants. Edge orientations and vertex names are conventional. For larger tensors the intrinsic object is the set of linear dependencies of the rays. There need not be an ordinary graph realizing them.

## 5. Which symmetry has to break?

The scalar Laplacian preserved the symmetry of treating all left rows alike. In the present description, a right direction carrying an operator invariant under all left orthogonal actions has to carry a right multiplication. For a unit right direction, its power cost is at least the number of left rows times the $p$th power of the Frobenius norm of the corresponding right matrix. The identity on the right data must be a sum of these rank-one coordinate maps. Schatten power subadditivity applied to that identity gives at least the classical product count. Equivalently, at the level of exact counts, every nonzero invariant current costs at least the row count and the right measurements must span the whole dual.

The cost of the seven equiangular terms drops below eight for $0<p<0.2546409052\ldots$ using the separated power sum. This is a comparison with **all** such row-invariant currents when right forms have unit norm. The crossing with eight has not been shown to be the full global transition. At larger orders one can tile two-by-two blocks to get the same strict separation in the presence of at least one full triple of two-element index blocks, leaving all other monomials untouched.

### The other end of the power scale

One can prove a complementary statement without choosing a graph. Consider the **separated** objective $\sum w_i^p$ over all finite decompositions of square multiplication of order $n\ge2$. It is minimized by classical multiplication throughout

$$
             1-\frac{1}{(2+\sqrt2)n^3}\le p<1 .
$$

The value is $N=n^3$. All minimizing terms have weight one, and correspond to an orthonormal basis of product vectors in the space of the three indices. Here is a direct argument.

For a unit simple tensor $u=A\otimes B\otimes C$ put $s=\langle T,u\rangle=\mathrm{tr}(ABC)\le1$. Equality requires $A=xy^T,B=yz^T,C=zx^T$ for unit vectors $x,y,z$, by equality in the Frobenius and operator norm inequalities. Call such a tensor $v$ a unit classical term. For any such $v$,

$$
                 s-2\langle v,u\rangle\le1.
$$

Rotate the three index bases to make $v$ a coordinate term. Its sign is reversed in $T-2v$. Taking entrywise absolute values of the three matrices bounds the contraction by one as before. In particular negative contributions at $v$ are controlled by $1-s$.

Conversely for every $u$ there is a unit classical term $v$ with $\langle v,u\rangle\ge1-K(1-s)$ for $K=2+\sqrt2$. If $s\le1/\sqrt2$ choose a zero pairing by taking $x\perp Ay$. Otherwise write $A=\sum a_j x_jy_j^T$ in decreasing singular order, $d_j=y_j^T BCx_j$. Then $\sum|d_j|\le1$ by Cauchy–Schwarz and $a_2\le1/\sqrt2$. Hence $d_1>0$ and

$$
  s\le d_1+(1-d_1)/\sqrt2,\qquad
  a_1d_1\ge s-(1-d_1)/\sqrt2\ge1-K(1-s).
$$

Take $x=x_1,y=y_1$ and $z$ along $B^T y$. This achieves $a_1d_1$.

In a decomposition let $L=H-N=\sum w_i(1-s_i)\ge0$, using $\langle T,T\rangle=N$. For each $i$ test the full sum against its chosen $v_i$. The contribution from the other terms is at least $-\sum_{j\ne i}w_j(1-s_j)/2$. Since $\langle T,v_i\rangle=1$, it follows that $w_i\le1+KL$. Therefore

$$
             \sum w_i^p\ \ge\ \frac{N+L}{(1+KL)^{1-p}}.
$$

The right side increases strictly for $L>0$ in the stated interval, by differentiation. Equality at $N$ forces $L=0$, all terms exposed and all weights one. Regrouping indices sends $T$ to the identity on the $N$-dimensional space of triples and $v$ to the orthogonal projector onto $x\otimes y\otimes z$. A sum of $N$ unit projectors equals the identity exactly for an orthonormal basis. At $p=1$ there are also redundant tight frames. The nuclear value $N$ is classical, see [Derksen](https://arxiv.org/abs/1308.3860).

The intervals at the two ends leave a gap. Pinning down the ground states inside it is a separate problem.

## 6. What is missing

What remains is to discover global minimizers without an existing classification of short algorithms. The [single-resolution problem](resolution-limit.md) gives a warning about that search and a second geometry. Rates of growth of the coefficients and rates of coalescence of the support can be studied together. In the two-by-two example they determine the whole limiting curve. Beyond that example the first question is which restrictions of the multiplication tensor still carry a large rank after the directions of concentrating mass have been removed.
