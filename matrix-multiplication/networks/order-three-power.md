# A gap in the coefficient mass of three-by-three minimizers

For real three-by-three multiplication, write an exact algorithm as $T=\sum_i w_i u_i$ with $w_i>0$ and unit simple tensors $u_i$, using Frobenius norms. Let $H=\sum w_i$. We examine the separated power cost $F_p=\sum_i w_i^p$ and, in the last paragraph, the distinct multiscale functional $\mathcal G_p$ from the [continuum notes](continuum.md). The separated problem allows all real directions in each slot.

## Classical and higher-mass minimizers coexist at a transition

For every $0<p<1$, **any formula with $27<H\le27+1/8200$ costs strictly more than the classical value 27**. The excluded range is uniform in $p$ and allows any finite number of products.

Put $L=H-27$. Testing the decomposition against $T$ gives $L\ge0$ because $\langle T,u_i\rangle\le1$ and $\|T\|^2=27$. The stability estimate in [the continuum proof, section 5](continuum.md) gives $w_i\le1+(2+\sqrt2)L$. In brief, associate to $u_i$ a classical unit term $v_i$ with $1-\langle v_i,u_i\rangle\le(2+\sqrt2)(1-\langle T,u_i\rangle)$. For every unit simple $u$, the inequality $\langle T-2v_i,u\rangle\le1$ follows by changing bases and taking entrywise absolute values. Testing the full decomposition on $v_i$ gives the stated cap.

Use the slightly larger cap $U=1+7L/2$. Concavity puts the minimum of the sum of powers at fixed total mass and cap at a list comprising as many full caps as possible and at most one remainder. This follows by moving weight from the lesser of two partially filled entries to the greater. In the stated interval there are 26 full entries and a remainder $1-90L$. The product of these 27 positive entries satisfies
$$
 (1+7L/2)^{26}(1-90L)\ge(1+91L)(1-90L)=1+L-8190L^2>1.
$$
AM–GM applied to their powers gives $F_p>27$. At $H=27$ every weight is at most one. Equality $F_p=27$ requires every weight to be one. The equality condition for the trace contraction then identifies the terms with the projectors onto an orthonormal basis of product vectors in the three index spaces, as in the continuum note.

Let $f(p)$ be the global minimum of $F_p$. There is a terminal transition
$$
 p_* = \sup\{p\in(0,1): f(p)<27\}.
$$
**At $p_*$ a classical formula and a formula with $H>27+1/8200$ both attain 27.** This establishes a separation in coefficient mass even with a continuum of allowed directions. It leaves the exact value of $p_*$ and the support of the second minimizer open.

Here are the compactness details. A linearly dependent list of weighted simple directions admits a nonzero variation of weights preserving the tensor. On the feasible interval along this variation the sum of powers is strictly concave. A finite endpoint eliminates an atom without raising the cost, choosing the better endpoint when both are finite. For an infinite endpoint use that the cost there tends to infinity. Repetition leaves at most $9^3$ terms. Allowing zero weights to pad this list, weights of any minimizing sequence of bounded cost stay bounded uniformly when $p$ ranges in a compact subinterval of $(0,1)$. The unit directions are compact and the moment condition is closed. Thus minima are attained and $f$ is continuous there.

An embedded balanced two-by-two product with 19 untouched terms costs $19+(2\sqrt2)^p+6(8/(3\sqrt3))^p$, strictly below 27 up to the crossing $p\approx0.25464091$. At the high end the continuum bound gives exclusively classical minima for $p\ge 1-1/[27(2+\sqrt2)]$, $p<1$. Thus $p_*$ lies in the interior of $(0,1)$. Along a sequence with $f(p)<27$ tending to $p_*$, minimizers have $H>27+1/8200$. A compact subsequential limit is an exact minimizer at $p_*$ with $H\ge27+1/8200$. Equality in this last bound would violate the strict power estimate. Continuity gives $f(p_*)=27$, so a classical formula coexists there. In particular $p_*$ lies strictly below the high-end bound. This proof need not assume a single phase at all lower powers.

## Which continuous models can supply the winning formula?

The distance interaction on index-space measures selects the regular tetrahedron. Its algorithm is never a global minimizer of the separated power cost on the larger space of all products, even after independent changes of the three index bases.

The best cost on that whole orbit is $S(p)=(\sqrt{27})^p+24(\sqrt{27/8})^p$ by [the frame inequality](order-three-cubature.md). Write $B(p)$ for the cost of the published 23 products in the stored basis. The squared Frobenius weights, with multiplicities, are $1,2,4,6,8,12,24$ with counts $1,3,6,3,1,6,3$, respectively. Direct rational root brackets give
$$
 B(1/16)<24.370<25,\qquad B(1/8)<25.839<26.037<S(1/16),
 \qquad S(1/8)>27.123 .
$$
Monotonicity of the two expressions proves the claim on $(0,1/16]$, $[1/16,1/8]$, and $[1/8,\infty)$, using the classical formula on the last interval. This compares the costs of complete algorithms, without extrapolating product counts from a plot. [Published formula](https://arxiv.org/abs/1801.00843) · [Exact inequalities](order_three_power.py)

For the actual multiscale functional, the positive mass charge is $\sqrt p H$ and the largest scan radius is $p$. At $p=1/100$ all 27 classical directions have disjoint scan balls at every radius, giving $\mathcal G_p=27+27/10=29.7$. Subadditivity bounds every scan of the 23-term competitor by $B(p)$, so $\mathcal G_p\le B(1/100)+B(1)/10<29.504$. Thus the unrestricted multiscale inverse already excludes the classical algorithm at this explicit parameter. The inequality is an upper bound on the global minimum. [Exact check](order_three_power.py)
