# Packing disjoint two-by-two products in three LITA levels

At order $32^3=32{,}768$ a bilinear circuit over $\mathbb C$ uses at most **2,849,937,003,533 products**. This saves 1,269,628,467 products (0.04453%) against the direct third tensor power of the [pinned LITA-32 decomposition](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/README.md). The packing leaves the one-level formula intact.

This is an application of [Schönhage's tensor-power method](https://doi.org/10.1137/0210032). Kauers, Moosbauer and Wood describe the eight-to-seven step and its history in [*Exploiting the Structure in Tensor Decompositions for Matrix Multiplication*, p. 1](https://arxiv.org/pdf/2602.11041#page=1) and work out a three-factor example on [p. 5](https://arxiv.org/pdf/2602.11041#page=5). Here the additional step is to pack several different assignments of the shared slots into the same triple of LITA components. The argument uses proportional factors in the tensor. It needs no elliptic interpolation. We make no rank record claim.

## How the three slots interact

Write the base decomposition as $\sum_t U_t\otimes V_t\otimes W_t$. The first two slots are input forms. The third vector tells how the product enters every output. Color these slots $0,1,2$ respectively. Treat each of the 14,180 term labels as a vertex and join two labels by color $c$ when their vectors in slot $c$ are proportional.

The [checker](cube_packing.py) computes this graph directly from the rational rows. Every line occurs once or twice in each slot. Each color has 717 edges, with 239 equal pairs and 478 opposite pairs. There are 11,312 isolated vertices and 717 paths on four vertices. Each path uses all three colors once, and 239 paths have each possible middle color. A path can be reversed without affecting the calculation.

In the third power each term label is an ordered triple. Choose one path per tensor factor. The $4^3$ labels form a box. Assign a different color to each factor, then in each path select the edge of its assigned color. The Cartesian product of the three edges gives eight labels, a cube. Its bit $\alpha$ indexes the two endpoints of the edge assigned color 0. Use $\beta$ for color 1 and $\gamma$ for color 2.

Changing $\alpha$ leaves the left input line fixed. Changing $\beta$ leaves the right input line fixed. Changing $\gamma$ leaves the output line fixed. If the ratios of the two representatives on the three chosen edges are $s_U,s_V,s_W$, their magnitudes are all one here. Write $X_{\beta\gamma}$ for the left vector at $\alpha=0$, $Y_{\gamma\alpha}$ for the right vector at $\beta=0$, and $Z_{\beta\alpha}$ for the output vector at $\gamma=0$. The cube contributes
$$
\sum_{\alpha,\beta,\gamma=0}^1
 (s_W^\gamma X_{\beta\gamma})\otimes
 (s_U^\alpha Y_{\gamma\alpha})\otimes
 (s_V^\beta Z_{\beta\alpha}).
$$
Indeed the three scalar ratios have simply moved to the next slot of their terms. Evaluating the first two parenthesized arrays on the inputs and multiplying them as two-by-two matrices gives the coefficients of the third array. Strassen's seven products suffice. This substitution holds even if the four vectors in a slot are linearly dependent. All gates remain bilinear, so the same identity works on ordered matrix blocks.

## Packing the six assignments

Two assignments are disjoint precisely when in at least one factor they choose the two **outer** edges of that path. All other choices of two edges intersect, including two copies of the same edge. The following table is exhaustive up to renaming colors and permuting the three factors. In each string the positions refer to tensor factors, and the digits give colors.

| Middle colors | Disjoint assignments | Maximum | Ordered middle-color triples |
|---|---|---:|---:|
| 000 | 012, 120, 201 | 3 | 3 |
| 001 | 012, 021, 210 | 3 | 18 |
| 012 | 021, 102, 120, 201, 210 | 5 | 6 |

For either of the first two rows, the six assignments split into three conflicting pairs $(012,102)$, $(021,120)$, $(201,210)$. At most one assignment from each pair can be chosen. In the last row the assignment 012 intersects every other one. The listed five are pairwise disjoint. Distinct boxes have disjoint term labels, so the selections can be used independently in every box.

The maximum number of such disjoint cubes is therefore
$$
(21\cdot3+6\cdot5)\,239^3=1{,}269{,}628{,}467.
$$
Using a single fixed assignment throughout would save only $717^3=368{,}601{,}813$. The improvement follows from varying the assignment within a box. Replacing each packed cube once gives the finite count
$$
R_{\mathbb C}(32768)\ \le\ 14180^3-93\cdot239^3
=2{,}849{,}937{,}003{,}533.
$$

### Why the same pattern needs three levels

Suppose eight distinct labels are indexed by three bits, and flipping a bit preserves the projective line in its designated slot. A pair of nonzero simple tensors can be proportional only if their factors are proportional at each position. Thus in a projection to one tensor coordinate each bit flip either stays at a vertex or follows the edge of that bit's color.

If a flip in direction $a$ follows an edge, consider a square face with another direction $b$. Its projection is a closed walk in a tree with possible stationary steps. Each traveled edge must be used at least twice. The opposite $a$ step must therefore traverse the same edge, since the other two steps have color $b$. Both $b$ steps must stay fixed, since they start at different ends of the $a$ edge and cannot follow one common edge of another color. Propagating across the faces shows that a nonconstant coordinate depends on only one bit. Three varying bits need at least three coordinates. At depth three each bit uses exactly one coordinate, so the packing above exhausts this type of cube. In particular there is no such saving at $32^2=1{,}024$ in the original line graph.

This optimality statement concerns disjoint substitutions of this type on the supplied term labels. Changing the decomposition, combining overlapping contributions or using another tensor identity falls outside the argument.

## Finite costs and recurrence

With $M=2{,}849{,}937{,}003{,}533$, grouping $m=3a+b$ levels into triples and $0\le b<3$ remaining levels gives $M^a14180^b$ products at order $32^m$. Recursing on the new bilinear formula gives the exponent $\log_{32768} M\approx2.75827114455$ for this construction, compared with $\log_{32}14180\approx2.75831398243$ for the original recursion.

The local arithmetic cost gives a warning. Hold the input forms and the four output vectors of each cube fixed, with signs folded into the forms. A direct two-by-two product uses eight products and four sums. The seven-product schedule in the checker uses 18 sums or differences. Under the ordinary convention of six real operations per complex product and two per complex addition, it costs **22 extra real operations** per cube at scalar leaves. This comparison charges each cube separately and allows no cross-cube sharing of sums. The exponent improvement alone gives no speed guarantee at the stated order.

## Verification

Run `python3 -B cube_packing.py` with NumPy, or pass `--archive PATH` for a local copy of the pinned LITA-32 archive. The program checks its SHA-256 digest, classifies all three slots exactly over the rationals, checks all 64 coefficients of the signed Strassen substitution for each of eight sign choices and enumerates the 64 subsets of the six assignments for each of 27 middle-color triples. It counts the boxes by multiplicity. It does not materialize the full tensor power or time a matrix product. The independent [one-level tensor certificate](retained-advantage.md#reproducible-exact-certificate) checks the underlying LITA identity.
