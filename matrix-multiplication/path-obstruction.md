# Why proportional-factor flips cannot shorten the LITA-32 square

**Result.** The [pinned LITA-32 scheme](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/README.md#lita) uses 14,180 bilinear products. Its square gives 201,072,400 products at order 1,024. Both counts are minimal **if each component of the initial proportional-factor graph must be computed separately**. This constraint persists under elementary flips of terms with a proportional factor, including after invertible changes of basis in each slot.

This is a restricted lower bound. It leaves open the rank of the full matrix multiplication tensor. Joint decompositions across components, global [two-factor dependencies](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/README.md#2-reducibility) and gates mixing the two inputs require separate analysis. The obstruction concerns one and two levels. It does not give a lower bound on the cost of a third level.

## The three slots

Write a rank-one term as $u\otimes v\otimes w$. Take one vertex per term and join vertices when their factors in a common slot are proportional. Color the edge with that slot, numbered $0,1,2$. Include **all three** slots, since a flip can also use a common output vector.

The [exact checker](path_obstruction.py) finds 11,312 isolated vertices and 717 paths of four vertices. Each path uses each color exactly once. Each color is the middle color on 239 paths. In every slot the three distinct lines on a path are linearly independent. For example, the terms with zero-based indices 10886, 10889, 10896, 10893 form a path with colors $0,1,2$ in that order. In local bases the path is supported on

$$
P=\{(0,0,0),(0,1,1),(1,1,2),(2,2,2)\}.
$$

Each triple indexes one elementary tensor with a nonzero coefficient. The proof allows arbitrary nonzero coefficients. Reversing a path exchanges its two end colors. Up to relabeling bases, the choice of the middle color therefore determines the support.

Write $V_{C,j}$ for the span of the factors of component $C$ in slot $j$. The checker certifies that $V_{C,j}\cap V_{D,j}=0$ whenever $C\ne D$. The count per slot is as follows.

| Pair | Number checked per slot | Dimension of joint span |
|---|---:|---:|
| Two isolated terms | All pairs by distinct projective lines | 2 |
| Path and isolated term | 8,110,704 | 4 |
| Two distinct paths | 256,686 | 6 |

This is pairwise separation. The whole list of subspaces can still have linear dependencies.

## Why the separation survives flips

An elementary flip replaces $u\otimes v\otimes w+u\otimes x\otimes y$ by
$$
u\otimes(v+\lambda x)\otimes w + u\otimes x\otimes(y-\lambda w).
$$
The same operation is available in the other slots, and proportional vectors can be rescaled before applying it. All new vectors remain in their component's original spans. A first flip crossing components would require a nonzero common line in one slot, contradicting separation. Global invertible maps in the three slots preserve intersections. A reduction using a shared factor stays within the same component for the same reason.

In the square the components are ordered pairs $(C,D)$. Each coordinate can move along its path while the other stays fixed. Distinct component pairs have disjoint spans in each slot since those spans are $V_{C,j}\otimes V_{D,j}$. If, for instance, $C\ne C'$, a linear map acting as the identity on $V_{C,j}$ and zero on $V_{C',j}$ separates the two product spans. This argument extends to arbitrary powers. The following rank calculation uses only the first two.

## Local rank by substitution

Take a tensor in coordinate bases with nonzero coefficients on a given support. Fix one coordinate $y$ in slot $i$, and suppose the $d$ terms using it satisfy two conditions.

* Their coordinates in some other slot $j$ each occur exactly once in the entire remaining support.
* Their coordinates in the third slot $k$ are pairwise distinct within the $d$ terms.

Delete all $d$ terms and call the residual tensor $T'$. Then
$$
\operatorname{rank} T=d+\operatorname{rank} T'.
$$

For the lower bound, restrict slot $j$ to the $d$ indicated coordinates by coordinate projection. The flattening against slots $i,k$ has rank $d$ by the two conditions. In any rank decomposition choose $d$ summands whose projected $j$ vectors are independent. Quotient slot $j$ by the span of their **full** vectors. This kills those summands while remaining injective on the span of the other $j$ basis vectors. Now delete coordinate $y$ in slot $i$. The image is a copy of $T'$ in independent bases, so the initial decomposition has at least $d+\operatorname{rank}T'$ terms. Adding the $d$ displayed terms back gives the reverse inequality.

An isolated factor leaves the rank unchanged when tensored with a path. For two paths, up to a common slot permutation and independent path reversals, the middle colors either agree or differ. The checker applies the lemma until the support is empty.

| Support | Successive values of $d$ | Exact rank |
|---|---|---:|
| One path | 2, 2 | 4 |
| Two paths with equal middle colors | 4, 4, 2, 2, 2, 2 | 16 |
| Two paths with distinct middle colors | 2, 2, 2, 2, 2, 3, 2, 1 | 16 |

Thus every component at one or two levels has rank equal to its number of displayed terms. Summing gives the stated costs under separate evaluation. The argument never assumes additivity of unrestricted tensor rank.

## Reproduction

Run `python3 -B path_obstruction.py` with NumPy from this directory. The optional argument is a local copy of the [coefficient archive](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/schemes/32x32x32_r14180.npz). The checker validates its SHA-256 and compares projective lines over the rationals. For the independence tests it reduces the rational entries modulo 65,521, projects the 1,024 coordinates to nine with a fixed seed, and verifies nonzero minors. A nonzero projected minor certifies independence over the rationals and the complex numbers. An unsuccessful projection would cause the check to fail. No probability of success enters the proof. Each substitution step prints the fixed slot, quotient slot, fixed index and number of terms removed. The [tensor identity check](retained-advantage.md#reproducible-exact-certificate) verifies the underlying multiplication formula separately.
