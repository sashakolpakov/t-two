# Seven products on two translates of an elliptic four-point orbit

Two complete translation orbits on a genus-one curve let us recover eight bilinear section values from **seven** scalar products. This depends on the relative position of the orbits. It explains the two relations previously found in the size-4 outer matrix formula and gives a way to share products across tensor powers.

## The curve and the two origins

In $\mathbb P^3$ with coordinates $z_0,z_1,z_2,z_3$ put

$$
f=z_0z_1-z_2z_3,\qquad g=z_0z_2-z_1z_3,\qquad h=z_0z_3-z_1z_2 .
$$

Take $X$ to be the complete intersection $f=g+2h=0$. On the Segre quadric $f=0$ write $z=(1,uv,v,u)$ on the affine chart. The second equation becomes $v(1-u^2)+2u(1-v^2)=0$. Substitution of $u=(x-1)/(x+1)$ gives

$$
(1-x^2)v^2+2xv+x^2-1=0 .
$$

Thus the projective model is a member of the manuscript's biquadratic family with $(a,b,c,d)=(1,1,2,1)$. Here $x$ denotes a coordinate on the complex curve. The Möbius substitution and Segre map extend on the projective factors. [Source and notation](torsor-sections.md)

Let $S,T$ be the signed permutations

$$
S z=(z_1,z_0,-z_3,-z_2),\qquad Tz=(z_2,-z_3,z_0,-z_1).
$$

They commute, square to the identity, and are symmetric. The symmetric matrices for $2f,2g,2h$ are $S,T,-ST$. In simultaneous eigen-coordinates each pair of eigenvalues $(s,t)\in\{\pm1\}^2$ occurs once. The relative eigenvalues of the second defining quadric to the first are $t(s-2)$, all distinct. A singular intersection point would therefore have support in only one eigen-coordinate and could not satisfy the first quadric. The smooth complete intersection of two quadrics has degree four and genus one.

The maps $S,T$ preserve both quadrics. A projective fixed point of $S,T$ or $ST$ is supported on at most two joint eigen-coordinates. For two such coordinates the quadrics are independent equations in their squares, and the first quadric alone excludes a point with just one coordinate. Thus all three involutions act as translations by the nonzero points of the Jacobian's two-torsion subgroup.

Choose the points represented by $(1,0,0,0)$ and $(1,1,1,1)$. In fiber frames using the displayed representatives, their orbits are the four axes $e_i$ and the four lines represented by $b=(1,s,t,st)$ for $s,t=\pm1$. The third quadric $h=0$ cuts out exactly these eight points on $X$. They are distinct, and a nonzero section of $\mathcal O_X(2)$ has eight zeros counted with multiplicity.

## The relation that saves a multiplication

Take any two linear sections $U,V$ of $L=\mathcal O_X(1)$ with independently chosen coefficients. Their product is a section of $L^{\otimes2}$. In the specified frames,

$$
\sum_b U(b)V(b)=4\sum_{i=0}^{3} U(e_i)V(e_i).
$$

This follows by expanding $\sum_b bb^\top=4I_4$. The eight products span exactly seven dimensions as bilinear forms. Four squares are independent on the axes. Three cross monomials vanishing on the axes restrict on the other orbit to the distinct nonconstant characters $s,t,st$. Hence there is only one relation up to scale. Every coefficient is nonzero, so **any seven values recover the eighth**. Seven products are necessary when all eight values are required as linear outputs. This optimality statement applies to the correction family.

### Which translates give the saving?

There is an intrinsic test before choosing coordinates. Choose an origin $O$ on the smooth quartic $X$, identify it with its Jacobian, and put $\ell=[L(-4O)]$. For two disjoint orbits $P+X[2]$ and $Q+X[2]$, let $D$ be the divisor of their eight points. Then the eight products can be evaluated with seven scalar multiplications exactly when

$$
4P+4Q=2\ell\quad\text{in the elliptic group.}
$$

Indeed, restriction of quadrics to $X$ gives the full eight-dimensional $H^0(X,L^2)$. There are ten quadratic monomials and the degree-two part of the complete-intersection ideal has dimension two. The kernel of evaluation at $D$ is $H^0(X,L^2(-D))$. This degree-zero line bundle has a section precisely when it is trivial, in which case its space of sections has dimension one. The sum of the four two-torsion points is zero, so the class of $D-8O$ is $4P+4Q$. This proves the rank test. Any seven of the points impose independent conditions because their residual line bundle has degree one and exactly one section. A rank-seven relation thus recovers any missing value with linear operations. In the rank-eight case, eight independent output forms require at least eight products in a linear reconstruction.

For a fixed $P$, the equation for $Q$ has sixteen solutions, grouped into four cosets of $X[2]$. All four are disjoint from the first orbit except when $8P=2\ell$, in which case three are disjoint. In the displayed example the extra quadric $h$ supplies the section with divisor $D$. This criterion explains why moving the second origin generally loses the saving, and which choices restore it.

### Controls

- **Same origin twice.** Repeating the first orbit gives quadratic evaluation rank 4 and repeats the same data.
- **An independently moved origin.** Keep the axes and replace the second origin by $z=(1,2v,v,2)$ where $4v^2+3v-4=0$. This point lies on $X$. The four quadrics $h,\ z_0z_1+z_2z_3,\ z_0z_2+z_1z_3,\ z_0z_3+z_1z_2$ vanish on the axes. On the new orbit they transform by the four distinct characters of $\langle S,T\rangle$. Their values at $z$ are $3v/2,4v,5v,2(1+v^2)$, all nonzero. Thus they span four more dimensions and the rank rises to **8**. Merely choosing two full orbits gives no saving.
- **Quotient coordinate alone.** The points $e_0$ and $e_2$ have the same $x$ coordinate on the biquadratic. The section $z_0^2$ takes values 1 and 0 in these frames. Retaining only this quotient coordinate loses an output.
- **Higher powers on the same curve.** On the original eight points, monomial evaluation in degrees 1, 2, 3 and 4 has rank **4, 7, 8 and 8**. Surjectivity persists in higher degrees by multiplying by a linear form nonvanishing at all eight points. The saving is specific to quadratic sections here. [Exact orbit checks](curve_corrections.py)

## Converting the geometry into a matrix circuit

In a block multiplication, the right correction at inner indices $j<\ell$ is $(p^\top Z_{j\ell})(p^\top Z_{\ell j})$ for a known outer coefficient vector $p$. The block entries in $Z_{j\ell}$ and $Z_{\ell j}$ are arbitrary inputs. The recognition step checks that eight distinct right forms are images of the eight curve points under one injective linear map, up to individual nonzero fiber scales. It adjusts each quadratic weight for the square of the corresponding scale. The linear sections can therefore vary with the matrices while the same interpolation applies to every inner pair.

The search tests fundamental dependencies of squared right forms after projective deduplication. In the six formulas below, the matched supports are disjoint and exhaust the fundamental dependencies. This is a statement about the supplied decompositions. [Recognition code](orbit_match.py) · [Size-3 cyclic formula](https://arxiv.org/abs/1801.00843) · [Lille formulas](https://fmm.univ-lille.fr/)

| Outer matrix size | Distinct right forms | Pairs of four-point orbits recognized |
|---:|---:|---:|
| 3 | 20 | 0 |
| 4 | 48 | 2 |
| 5 | 90 | 0 |
| 6 | 145 | 1 |
| 7 | 237 | 2 |
| 8 | 336 | 14 |

At size $16=4\cdot4$, six inner pairs each save two products, giving **2,196** instead of 2,208. The compiler substitutes the curve relation itself into the gates and verifies all 256 output polynomials over $\mathbb Q$. This supplies a geometric realization of an existing count in this repository. A second compilation using the size-8 outer formula with inner size 2 saves 14 products, giving 2,338. The size-4 outer construction remains cheaper at that size. [Gate compiler](curve_corrections.py) · [Earlier linear-elimination derivation](shared-corrections.md)

## External tensor powers

On a product of $m$ copies of $X$, take the external product of the line bundles and the Cartesian product of sample sets. A sampled projector becomes $p_{i_1}p_{i_1}^\top\otimes\cdots\otimes p_{i_m}p_{i_m}^\top$, after permuting the tensor indices. For a single eight-point set the span has dimension $7^m$ and admits a basis of that many original products. This holds for arbitrary sections of the external product because the projector identity holds on the entire tensor space.

For the size-4 outer matrix formula, 16 of the 48 projectors belong to the two matched eight-point configurations. Each configuration uses its own embedding. The other 32 projectors are retained directly. The complete list has dimension 46, verified by rational elimination. Tensoring the list $m$ times gives $48^m$ block multiplications and $46^m$ independent corrections per inner pair. For inner size $k$ and $b=\binom{k}{2}$ this constructs a $(4^m k)\times(4^m k)$ product using at most

$$
48^m(k^2+kb)+46^m b
$$

complex scalar products. Only the pure corrections are globally interpolated. The other gates are the ordinary mixed and row-correction products. At $m=2,k=4$ this gives **104,856** products for arbitrary $64\times64$ matrices, saving **552** against the previous $48\cdot2,196=105,408$ construction. The executor counts each input-dependent multiplication and checks all 4,096 entries on a dense integer fixture. The tensor identities establish the formula over $\mathbb C$. A published size-32 bilinear formula composed with a seven-product size-2 formula already gives 99,260. [Exact executor](orbit_powers.py) · [Published size-32 comparison](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/README.md)
