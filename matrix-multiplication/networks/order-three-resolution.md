# What one resolution measures for three-by-three multiplication

For the real tensor `T(A,B,C) = tr(ABC)` on three copies of the nine-dimensional matrix space, the two-cluster construction in [the single-resolution note](resolution-limit.md) attains the limiting minimum throughout a computable interval. Let $p,\varepsilon\downarrow0$ with $\varepsilon^{-p}\to r$. Let $r_*$ be the positive root greater than one of $2r^3-3r^2=3$, approximately $1.91082008$. Then

$$
\lim M_{p,\varepsilon}(T)=2r^3 \qquad (1\le r\le r_*).
$$

Here $M$ is the minimum normalized ball scan over positive measures on the oriented unit simple tensors with first moment $T$, using Frobenius norms on the three factors and ambient Euclidean balls. There is no charge for total mass. At $r=1$ the limit is two, although the matrix product has 27 classical monomials. The number two counts the visible clusters in this experiment. The construction inside them still evaluates a signed finite difference for each monomial. The endpoint $r_*$ comes from the lower bound below. Whether the formula extends past it is open here.

## Removing the directions of large clusters

The cubic finite difference in [the two-by-two proof](resolution-limit.md) works for any trilinear tensor. Applying it to each of the 27 monomials with step $h=p\varepsilon$ puts the atoms in two antipodal clusters of diameter $O(h)$ and mass $O(h^{-3})$ each. The resulting upper limit is $2r^3$.

For the lower bound use the [atomicity of a scan minimizer](continuum.md). There are at most $D=9^3$ atoms. Group atoms whose open scanning balls overlap, taking connected components. Each group has diameter $O(D\varepsilon)$. Its cost is at least $M_i^p$ for its total mass $M_i$, by $x^p\ge M_i^{p-1}x$ on $[0,M_i]$. Different groups have disjoint scans up to a null set. Pass to a subsequence attaining the lower limit, order the groups by decreasing mass and assume $M_i^p\to z_i$, padding by zeros.

Orient the unit factors of the atoms in a group consistently towards an anchor. Their deviations from the corresponding mass-weighted factor averages $a_i,b_i,c_i$ are $O(\varepsilon)$. The first-order deviations have weighted sum zero, so the group moment differs from $M_i a_i\otimes b_i\otimes c_i$ by $O(M_i\varepsilon^2)$. The norm of the group moment is $(1+o(1))M_i$, since all its unit directions lie in a shrinking ball. For $z_1>1$ the mass $M_1$ diverges. The triangle inequality for the fixed total moment then gives $M_1\le O(1+D M_2)$ and hence $z_2=z_1$.

Suppose $r>1$ and the lower limit were strictly below $2r^3$. We have $z_1<r^3$, since otherwise the two largest groups already exhaust the budget. Call a group large when $z_i\ge r^2$, and write $k$ for their number. If any group is large, at least two are. Four or more are unaffordable because $r\le r_*<2$.

In each factor project orthogonally off the span of the mean directions of **all** $k$ large groups in that factor. Enlarge the excluded space to dimension $k$ if necessary. Every factor of every atom in a given large group now has norm $O(\varepsilon)$, so its projected group moment is $O(M_i\varepsilon^3)=o(1)$. Each remaining group has $M_i\varepsilon^2\to0$ and contributes at most one simple tensor up to vanishing error. Those with $z_i<1$ vanish even before projection. Passing to limits of the three subspaces on compact Grassmannians, the restriction of $T$ to three codimension-$k$ subspaces therefore has real border rank at most the number of residual groups with $z_i\ge1$. This argument allows the residual masses themselves to diverge.

**A sharper projection for two large groups.** Write $M=M_1$, and let $L$ be the largest mass after the first two, or zero if none remain. Then $M_2$ is bounded below by a constant times $M$ by the triangle inequality above. Let $d_B,d_C$ be the sines of the angles between the two mean lines in the respective factors. Project the tensor equation in mode $B$ alone, off the first group's mean line. The first mean product disappears. The projected second mean product has norm at least a constant times $M_2d_B$, because all factor averages have norms tending to one. The errors in replacing the first two moments by their mean products have total norm $O(M\varepsilon^2)$. All other groups together have norm at most $DL$. The fixed target has bounded norm. Repeating the argument in mode $C$ gives

$$
\max(d_B,d_C) \le O\big((1+M\varepsilon^2+L)/M\big).
$$

Now project off both mean lines in mode $A$, and off just the first mean line in modes $B,C$. The first group's projected moment is still $O(M\varepsilon^3)$. For the second group, expand each factor about its own mean. The constant term vanishes by the projection in mode $A$, and the linear fluctuations sum to zero. Each quadratic term has two fluctuations of size $O(\varepsilon)$ and one projected mean of size $O(\max(d_B,d_C))$ or zero. Its projected moment is therefore bounded by

$$
O\big(M\varepsilon^3+M\varepsilon^2\max(d_B,d_C)\big)
=O\big(M\varepsilon^3+\varepsilon^2+M\varepsilon^4+L\varepsilon^2\big)=o(1).
$$

The last step uses $z_1<r^3$ and $z_3<r^2$. The same compactness argument now gives a restriction of codimensions $(2,1,1)$ whose border rank is at most the number of residual groups of unit or greater limiting cost.

## How much multiplication survives the projections?

The following lower bounds hold for **every** choice of one subspace per factor of the stated codimensions.

| Codimensions | Lower bound on border rank of the restriction |
| --- | ---: |
| $(0,0,0)$ | 14 |
| $(2,1,1)$ | 7 |
| $(3,3,3)$ | 3 |

**Full spaces.** Take slices in the first input at $I$, $D_0=\operatorname{diag}(0,1,2)$ and a cyclic permutation matrix $S$. Identify the output with matrices by the trace pairing. The slices are the operators $I,L_{D_0},L_S$ of left multiplication on the nine-dimensional space. Form

$$
\begin{pmatrix}
0&I&L_{D_0}\\
-I&0&L_S\\
-L_{D_0}&-L_S&0
\end{pmatrix}.
$$

Eliminating the first two block rows leaves the commutator of $L_{D_0}$ and $L_S$, up to sign. It is invertible because $D_0S-SD_0$ is a cyclic shift with three nonzero entries. Thus the displayed matrix has rank 27. For the shift $Se_j=e_{j+1\bmod3}$ its determinant is 8 in the row-major matrix basis. For a simple tensor the same construction is a three-by-three skew matrix tensored with a rank-one matrix and has rank at most two. Matrix-rank upper bounds persist under limits, giving border rank at least $\lceil27/2\rceil=14$. This bound suffices for the cost estimate.

**Singular subspaces.** A linear space of singular real three-by-three matrices has dimension at most six. In dimension six it consists either of all maps killing a common line or of all maps with image in a common plane. For a short proof, if all matrices have rank at most one then they share a row-factor line or a column-factor line. Two rank-one tensors with independent factors on both sides have a rank-two sum. Comparing every element to one fixed nonzero element confines the space to the union of its two common-factor subspaces, hence to one of them. Its dimension is at most three.

Otherwise change bases to put a rank-two element into the form $A=\operatorname{diag}(1,1,0)$. Write another element as $B=\left(\begin{smallmatrix}E&v\\w^T&b\end{smallmatrix}\right)$. The first two coefficients of $\det(A+tB)=0$ give $b=0$ and $w^Tv=0$. Thus the image of $B\mapsto(v,w)$ is totally isotropic for the split quadratic form $w^Tv$ in dimension four and has dimension at most two. The kernel has dimension at most four. At total dimension six it contains all upper-left blocks $E$. For each $(v,w)$ in the image, singularity now gives $w^T\operatorname{adj}(E)v=0$ for every two-by-two $E$. The adjugates range over all two-by-two matrices, so $v=0$ or $w=0$. A linear subspace contained in this union is contained in one summand. This proves the classification.

**Proper subspaces.** If the first subspace contains an invertible $A$, the slice $\operatorname{tr}(ABC)$ in $B,C$ has rank nine. Restricting these arguments loses at most the sum of their codimensions. For $(2,1,1)$ the seven-dimensional first space contains an invertible by the dimension bound, giving at least $9-1-1=7$. For $(3,3,3)$ an invertible in any slot gives at least $9-3-3=3$ by cyclicity. The only remaining case has three singular subspaces.

In that last case the classification says that each of the three matrix spaces restricts exactly one of its two index spaces to a plane. For example matrices with range in $P$ form $P\otimes (\mathbb R^3)^*$, and matrices with kernel containing a line $L$ form $\mathbb R^3\otimes L^\perp$ in Euclidean coordinates. At an index contracted by the trace, the effective index dimension is the rank of the pairing of its two incident spaces. It is three for two full spaces, two for a full space and a plane, and at least one for two planes. Independent changes of bases at the two ends reduce each pairing to an identity of this rank with zero rows and columns. Three plane restrictions distribute among the three indices as $(1,1,1)$ or a permutation of $(2,1,0)$. The resulting rectangular multiplication tensor has index sizes $(2,2,2)$ or $(d,2,3)$ up to permutation, with $d\ge1$. Its largest ordinary flattening has rank at least four or six, respectively, proving the claimed lower bound.

## Counting the surviving groups

The polynomial $2r^3-3r^2-3$ is strictly increasing for $r>1$. It changes sign between $1.910$ and $1.911$. With no large group, the projected-rank argument requires at least 14 groups of unit or greater limiting cost, and $2(1.911)^3<14$. With two large groups the cost is at least $2r^2+7$, which exceeds $2r^3$ since $2(1.911)^2(1.911-1)<7$. With three large groups it is at least $3r^2+3\ge2r^3$ by the definition of $r_*$. These exhaust the possibilities and contradict the assumed strict deficit, including at $r_*$. At $r=1$, a limit below two permits at most one group with $z_i\ge1$. Its mass stays bounded by the fixed moment and the vanishing of the other groups. Its limiting moment has rank at most one, contrary to the full-space flattening. This finishes the proof.

## The inverse on the logarithmic limit set

In the open interval $1<r<r_*$ the exact value also determines a unique **finite minimizing packet profile**. Set $\lambda=\log r$. The [logarithmic limit sets](resolution-limit.md) record limits
$(p\log d,p\log m_1,\ldots,p\log m_k)$ for exact representations partitioned into $k$ nonempty packets of diameter at most $d$ and mass at most $m_i$. Packet centers need not be distinct. On the slice with first coordinate $-\lambda$, the only point in these sets attaining the minimum of $\sum_i e^{y_i}$ is
$$
                   (-\lambda,3\lambda,3\lambda).
$$
This specifies the number and mass exponents of the visible packets. It imposes no preferred direction for their common projective pole. The [two-packet inverse](order-three-inverse.md) characterizes the feasible two-packet slice at general orders. Here the optimization allows any packet count.

To prove this, repeat the projections above with $d$ in place of $\varepsilon$ for any feasible sequence defining a finite logarithmic profile. The packet diameter bound alone gives the mean-product expansion and its errors. Take a subsequence on which the powers of the actual packet masses tend to limits $z_i$, reorder by actual mass, and use $z_i\le e^{y_i}$. If their sum were at most $2r^3$ with $z_1<r^3$, the four possible lower estimates would be $14$, $2r^2+7$, $3r^2+3$ and $4r^2$. All strictly exceed $2r^3$ in this open interval. Thus any profile of cost $2r^3$ must have $z_1=z_2=r^3$. Its other mass bounds would have to satisfy $e^{y_i}=0$, which is impossible for finite $y_i$. Conversely, choose *any* unit simple tensor as the central direction in the exact cubic finite difference, and choose $h=p\exp(-\lambda/p)$. The 216 terms for the 27 monomials use at most the allowed 729 atoms. Each antipodal packet has diameter $O(h)$ and total mass bounded above and below by positive constants times $h^{-3}$. This realizes the stated profile.

For the overlapping-ball groups of actual scan minimizers we can use the same strict inequalities, with the bound $d=2D\varepsilon$. They give $M_1^p,M_2^p\to r^3$ and $M_i^p\to0$ for all $i\ge3$. The latter groups disappear even in norm. Since the two diverging group moments sum to a bounded tensor up to $o(1)$ and their norms are asymptotic to their masses, $M_2/M_1\to1$. Their normalized moments become antipodal. Additional packets whose logarithmic mass goes to minus infinity are invisible in the limiting cost. Other feasible profiles, for instance the 27 fixed classical terms, still exist. The argument concerns minimizers and makes no assertion of uniqueness of the whole feasible limit set.

### What the two packets must carry

There is a further constraint on the potentials inside the two dominant packets. Let $P$ be the tensor product of the three orthogonal projections off the first packet's individual factor means. For each atom in packet $i$ write its consistently oriented unit factors as $a_i+\delta a,b_i+\delta b,c_i+\delta c$, with $a_i,b_i,c_i$ the packet means. Let $\mathbb E_i$ use the relative masses within packet $i$. Then along any sequence of scan minimizers in the open interval above,
$$
 P T=\sum_{i=1}^2 M_i P\,\mathbb E_i[\delta a\otimes\delta b\otimes\delta c]+o(1).
$$
The norm of the left side is bounded below by a positive constant uniform over the three mean lines. Indeed the restricted tensor on any three hyperplanes has a slice of rank at least seven, by the invertible-matrix argument above. Compactness of the choices of lines gives the uniform norm bound.

For the first packet, projecting kills each mean factor. For the second packet the three projected means have norms $O(\varepsilon^2+1/M_1)$ by the one-mode angle estimate, now using $L=o(1)$ in all three modes. The projected mean product has norm $O(M_1(\varepsilon^2+1/M_1)^3)$ and the quadratic contributions have norm $O(M_1\varepsilon^2(\varepsilon^2+1/M_1))$. Both vanish, since $M_1\to\infty$ and $M_1\varepsilon^4\to0$ by $M_1^p\to r^3<r^4$. The first-order terms sum to zero. This proves the third-moment identity without prescribing a pole or an algorithm.

In fact the required subexponential mass correction is **divergent** for scan minimizers:
$$
                  M_1\varepsilon^3\longrightarrow\infty.
$$
To see this, in each dominant packet put $f(x)=\mu_i(B_\varepsilon(x))/M_i$. Its normalized integral is one. Its normalized integral of $f^p$ also tends to one, since the two packet lower bounds $M_i^p$ already exhaust the limiting scan. For $0\le f\le1$ we have $f^p-f\ge(1-p)f(1-f)$. The normalized integral of $f(1-f)$ is the average fraction of a ball missed by another ball centered at an independent atom in the same packet. For centers a distance $s$ apart that fraction is at least $c_D\min(1,s/\varepsilon)$, by slicing parallel to their displacement. The heaviest atom has relative mass at least $1/D$. It follows that the mean distance of the atoms to this anchor is $o(\varepsilon)$, since even the largest distance is at most $2D\varepsilon$. With orientations chosen toward the anchor each factor distance is bounded by a constant times the tensor distance. Centering at the factor averages consequently gives $\mathbb E_i\|\delta a\|=o(\varepsilon)$, while every $\|\delta b\|,\|\delta c\|$ is $O(\varepsilon)$. The norm of each mean third fluctuation is $o(\varepsilon^3)$. A bounded subsequence of $M_1\varepsilon^3$ would force $PT\to0$, contradicting the uniform bound. Thus the inverse recovers an exponent and a necessary third-order moment, while the rate of the divergent correction and the internal atom positions are undetermined by this proof.
