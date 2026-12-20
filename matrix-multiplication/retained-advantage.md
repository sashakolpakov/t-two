# Which savings survive at large sizes?

The [matched Metal runs](matched.md) time the two-level counts at orders 2,048, 3,072 and 4,096. The [grouped arithmetic bound](grouped-cost.md) charges all linear maps in a revised schedule. The [whole-tile derivation](whole-tiles.md) isolates the gain from elliptic interpolation on matrices of arbitrary order.

For arbitrary dense matrices there are three different comparisons. In the scalar model, one product of input-dependent complex numbers costs one, and fixed linear maps are free. In the real GEMM model we also count real multiply-adds and the surrounding linear work. A device benchmark measures elapsed time. Neither arithmetic model specifies the time of a memory transfer or a SIMD instruction.

The geometric starting points are Alexander Kolpakov's *Hidden prime orders from coincident curve values*, specifically the genus-one biquadratic, evaluation on several axes, and the requirement to keep the same input in correlated slots. [The specialization over the complex numbers](torsor-sections.md) gives the curve. [The two-orbit construction](two-orbit-interpolation.md) gives all eight sections, their scales and the proof of the one missing quadratic value. The incidence graph, choice of orientations and bounds below are matrix multiplication arguments.

## Tensor powers of the two-orbit circuit

Fix the inner matrix dimension $k\ge2$ and let $h=\binom{k}{2}$. A [paired leaf](paired-sections.md) takes $k^2+kh$ mixed products and $h$ pure corrections. With $m$ outer levels of the Lille size-4 tensor, $N=4^m k$. Independent leaves and joint interpolation respectively cost

$$
I_m=48^m(k^2+kh+h),\qquad T_m=48^m(k^2+kh)+46^m h .
$$

**Proof.** A right form $v$ contributes $(v^\top z)(v^\top z')$ at a given inner pair. The vectors $z,z'$ hold arbitrary entries of the right input at the two reversed inner positions. Their coefficient matrix is $vv^\top$. The 48 such matrices have rank 46 by two disjoint orbit identities and exact row reduction. For $m$ levels the coefficients are external tensor products of these matrices, up to a fixed permutation. Their span has dimension $46^m$. Its basis consists of actual sampled products, so interpolation only needs linear operations. This argument holds for arbitrary entries of the matrices. It requires both occurrences of $v$ to follow the same path.

Thus the fractional saving equals
$$
\frac{I_m-T_m}{I_m}=\frac{h}{k^2+kh+h}\left(1-(46/48)^m\right).
$$
For $k=4$ it tends to $6/46=13.04\%$. If instead $m$ is fixed and $k$ grows the fraction tends to zero. For a concrete large case, $m=5,k=4$ gives $N=4096$. The outer base still has exponent $\log_4 48$, larger than $\log_{32}14180$. A saving relative to independent Lille leaves alone cannot establish an advantage over LITA.

**Reconstruction cost.** Expand one tensor coordinate at a time. At step $j$ the list grows from $48^{j-1}46^{m-j+1}$ to $48^j46^{m-j}$. Each added value costs a weighted sum of seven values. Thus exactly $h(48^m-46^m)$ such sums suffice. A straightforward schedule uses six complex additions per removed product plus any fixed rescalings. This charges the interpolation work and explains why even a retained multiplication saving can lose on a GPU.

## Using LITA itself as the outer tensor

Put $R=14180$ and use the [pinned rational size-32 scheme](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/README.md). Its input forms $u_t,v_t$ give an edge from the line $[u_t]$ on the left to $[v_t]$ on the right. The same endpoint means proportional forms. Divide each by its first nonzero coefficient and absorb both factors into the output weights. This fixes a single frame for every occurrence of a line. In particular an equality on the right represents equality of entire right input blocks, even if the left blocks differ.

The exact counts in the pinned tensor are

| Left lines | Right lines | Edges per component | Components |
|---:|---:|---:|---:|
| 1 | 1 | 1 | 11,790 |
| 1 | 2 | 2 | 239 |
| 2 | 1 | 2 | 239 |
| 2 | 2 | 3 | 478 |

A right endpoint pays once for all pure corrections used in its incident products. A left endpoint gives the same option through $XY=(Y^\top X^\top)^\top$ at the leaf. The transposes are ordinary transposes, with no complex conjugation.

### Minimum number of endpoints at every depth

In the $m$-fold tensor product, proportional nonzero simple tensors have proportional factors in each position. One can see this by flattening at each position and comparing the resulting one-dimensional column spaces. Each tuple of original components therefore has disjoint vertex sets from every other tuple. Select the smaller side in each tuple.

This cover is optimal **among covers by identical projective lines**. In each two-by-two path choose the two edges of a perfect matching. Keep all edges in every other component. If the tuple contains $p$ paths, $a$ two-by-one stars and $b$ one-by-two stars, the retained edges include $2^p$ disjoint complete bipartite graphs with sides $2^a$ and $2^b$. They admit a matching saturating the smaller side of the tuple. Each matched edge needs a different endpoint. Summing the matching sizes proves the formula
$$
C_m=\sum_{a+b\le m}\binom ma\binom{m-a}b
239^{a+b}\,12746^{m-a-b}\,2^{\min(a,b)}.
$$
The factor $12746=11790+2\cdot478$ accounts for the balanced components. In particular $C_0=1$, $C_1=13224$, $C_2=174988418$. Other types of linear dependence can give additional reductions outside this model.

### A common trace direction in the last nine terms

There is one more exact dependence on each side. It comes from coordinated translations in an affine space of forms. The pair differences are all multiples of the same trace direction $D$. It is a separate construction from the two orbits on the elliptic curve.

Use zero-based row indices in the pinned LITA table. In the left column of the following table multiply the last four rows by $2/49,-2/49,-2/49,2/49$, respectively. Leave all other rows unchanged.

| Ordered forms | Left indices | Right indices |
|---|---|---|
| $F+D/2,\ G+D/2,\ G-D/2,\ F-D/2$ | 14171, 14172, 14174, 14175 | 14170, 14171, 14173, 14174 |
| $H-D,\ J-D,\ H+D,\ J+D$ | 14176, 14177, 14178, 14179 | 14176, 14177, 14178, 14179 |

Here $F,G,H,J$ are the respective pair midpoints, defined separately on each side. On the left $D=\operatorname{tr}$, on the right $D=-\operatorname{tr}/14$. In both cases $J=4F+(64/15)G+H$. The [checker](retained.py) verifies these equalities entry by entry in dimension 1,024.

For arbitrary input vectors $z,z'$ set $Q(L)=L(z)L(z')$. Its centered difference
$$
\Delta_s(L)=Q(L+sD)-Q(L-sD)=2s[L(z)D(z')+D(z)L(z')]
$$
is linear in $L$. Consequently
$$
\Delta_1(J)=8\Delta_{1/2}(F)+(128/15)\Delta_{1/2}(G)+\Delta_1(H).
$$
This recovers the last square from the other seven. Restore the squared scale when moving between representatives. The dependence is unique up to scale on each side after projective deduplication. On deleting the last representative, the [sparse elimination](verify_lita.cpp) finds 13,462 independent squares on each side modulo 65,521 after clearing denominators and applying the same invertible difference map as for the tensor check below. It processes rows indexed by pairs of coefficient positions, rare pairs first. A full-rank minor modulo the prime is nonzero over the rationals and over the complex numbers.

### Optimal dimension when correction values must be recovered

All edges supporting either relation are isolated one-by-one components. Group **all** 11,790 isolated edges together. On either side their squares have dimension 11,789. In each component tuple, use one orientation throughout the group, so that every required relation is available on its chosen side. This gives
$$
B_m=\sum_{a+b\le m}\binom ma\binom{m-a}b
239^{a+b}\,12745^{m-a-b}\,2^{\min(a,b)} .
$$
In particular $B_0=1$, $B_1=13223$, $B_2=174961971$.

**Lower bound in the same model.** Delete the edge 14179 in each tensor factor. It is isolated and belongs to both supports. The remaining endpoint squares on each side are independent, and so are their tensor products. Left and right corrections live on disjoint sets of variables. The matching argument on this smaller graph forces at least $B_m$ independent quadratic values even if every edge chooses its own orientation. For different inner pairs the monomial supports are disjoint. Thus $h B_m$ is optimal if the selected pure corrections must be produced as linear outputs of dedicated product gates. A different circuit could mix corrections into other gates or omit values by using cancellations in the final outputs.

**Reconstruction.** At most $C_m-B_m$ centered-difference reconstructions per inner pair suffice, expanding one tensor coordinate at a time. Each is a linear combination of seven earlier values and costs six additions plus fixed scalings. At 4,096 this removes 158,682 products and the direct reconstruction adds 952,092 complex additions. This is one reason to separate a multiplication count from runtime.

### Retained scalar saving

For $N=k\,32^m$, the paired-leaf circuit uses at most
$$
P_m(k)=R^m(k^2+kh)+B_mh.
$$
Indeed, orient each component tuple toward its selected side and cache its corrections once per selected line. The other gates are private to each edge. For proportional forms the normalized corrections are copied directly. Only the additional trace-pair relation requires interpolation.

Extending each selected side by a basis of 13,462 squares in one more factor gives $B_{m+1}\le13462 B_m$. Hence $\rho_m=B_m/R^m$ decreases to zero. Against independent paired leaves the fractional saving is $h(1-\rho_m)/(k^2+kh+h)$, positive at every depth $m\ge1$ and bounded away from zero for each fixed $k$.

For $k=4$ this proves a stronger comparison. Put $\omega_L=\log_{32}14180$. Since
$$
646538^5<14180^7,\qquad
\frac{P_m(4)}{(4\cdot32^m)^{\omega_L}}=\frac{40+6\rho_m}{R^{2/5}},
$$
the ratio is less than one at $m=1$ and decreases thereafter. The power law is a numerical reference for nonintegral recursion depths. The table below compares specific circuits at size 4,096. The leading term $40R^m$ retains the same exponent. Mixed scalar gates are used only at the bottom of the recursion.

### Where the elliptic relation helps inside LITA

For $k=16$ take the Lille size-4 tensor in cyclic order $(v,w,u)$ and use paired $4\times4$ scalar leaves. In this order both inputs have 48 distinct lines and exactly two disjoint eight-point relations among their squares. [The orientation checker](oriented_leaf.py) compiles both orientations, verifies every output polynomial and counts 1,920 mixed gates and 276 pure gates on the chosen side. All edges assigned to an endpoint use the same orientation and the same 276 pure values. Consequently
$$
T_m(16)=1920R^m+276 B_m <2228R^m .
$$
Here the comparator runs $m$ LITA-32 levels and finishes with LITA-16. The advantage in complex scalar products is at least $1-2196/2228$ (about $1.44\%$) at every depth. For the **specific contribution of the elliptic relations**, remove only the interpolation step and retain the same endpoint sharing. That costs $1920R^m+288B_m$. The extra saving is $12B_m$, whose share of total work tends to zero. It would be incorrect to credit the full retained advantage to the two orbits.

| Size | Named reference | Reference products | Share only right lines | Choose either side | Also use trace pairs |
|---:|---|---:|---:|---:|---:|
| 64 | LITA-32 with seven products per leaf | 99,260 | 98,543 | 98,304 | 98,303 |
| 512 | LITA-32 then LITA-16 | 31,593,040 | 30,941,388 | 30,875,424 | 30,875,148 |
| 1,024 | Two full LITA-32 levels | 201,072,400 | 201,072,400 | 201,072,400 | 201,072,400 |
| 2,048 | Two LITA-32 levels then seven products per leaf | 1,407,506,800 | 1,387,686,769 | 1,381,422,818 | 1,381,396,371 |
| 4,096 | Two LITA-32 levels then 46 products per leaf | 9,249,330,400 | 9,130,410,214 | 9,092,826,508 | 9,092,667,826 |
| 8,192 | Two LITA-32 levels then 316 products per leaf | 63,538,878,400 | 62,983,917,532 | 62,808,526,904 | 62,807,786,388 |
| 16,384 | Two LITA-32 levels then LITA-16 | 447,989,307,200 | 436,084,661,844 | 434,355,811,368 | 434,348,511,996 |

The last three columns use the same leaves, including orbit interpolation at sizes 512 and 16,384. Their correction dimensions are respectively $13463^m,C_m,B_m$. The relative saving between these columns tends to **zero**, since each correction term is $o(R^m)$. The retained fraction above is against independent leaves.

Some alternative bilinear compositions also beat the named references. Using the [published even-size LITA formula](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/README.md#lita), $R(n)=(n^3+9n^2+17n+12)/3$, padding 2,048 to $38\cdot54$ costs 1,405,833,732 products. Padding 16,384 to $22^2\cdot34$ costs 441,229,145,400. All three sharing schedules improve on these counts. This comparison does not establish a global minimum.

At size 512 the shared circuit costs 31,033,824 before applying the two-orbit relations. Thus 158,676 of the 717,892 saved products are from those relations. At size 1,024 the one-level hybrid with inner size 32 costs 213,055,544, so we keep the full LITA recursion. At size 4,096 the last column saves 37,742,388 over sharing only identical right lines. Applying the trace relation to right-only sharing too gives 9,130,248,664, still 37,580,838 higher. The pure Lille orbit circuit costs 11,427,936,576 at this size.

### Reproducible exact certificate

Run `python3 -B retained.py` and `python3 -B oriented_leaf.py` in this directory. The former uses NumPy, a C++17 compiler with 128-bit integers and the SHA-256-pinned archive. [Counts and graph](retained.py) · [Exact tensor checker](verify_lita.cpp) · [Calculator](counts.py)

The program also executes the 98,303-product construction on a dense $64\times64$ fixture modulo 65,521. The tensor and trace identities give the proof for arbitrary inputs. The fixture checks the schedule, including transposing the selected leaves and restoring their scales.

The checker clears the common denominator 1,058,400. In trace coordinates, apply $X\mapsto D X D^\top$ in each slot, where $D$ takes successive differences separately within each half and preserves the first element of each half. This unit triangular change of basis is invertible. Let $G=DD^\top$. The transformed target coefficient at $(ij,pq,rs)$ is $G_{jp}G_{qr}G_{si}$ times the cube of the denominator. The differenced input tables are sparse enough to accumulate one slice at a time. The check compared all 1,073,741,824 integer coefficients using 2,851,639,632 nonzero contributions. The input magnitude bound and row uniqueness ensure every partial sum fits signed 128-bit arithmetic.

## An order-preserving reduction for large rectangular GEMMs

The scalar mixed gates cannot be replaced indiscriminately by matrix products. A different restriction of the same two orbits works for rectangular tiles. In the quartic coordinates use
$$
a=z_0+2z_2,\qquad b=z_1+2z_3.
$$
These sections have no common zero on the curve. Setting both to zero reduces its equations to $3z_2z_3=0$ and $2(z_3^2-z_2^2)=0$, forcing all four coordinates to vanish. The four axes give directions $(1,0),(0,1),(2,0),(0,2)$. The other four points give $(1+2t)(1,s)$ for $s,t=\pm1$.

For complex matrices $A=X+iY$ of shape $M\times K$ and $B=U+iV$ of shape $K\times N$, take the ordered matrix sections $aX+cbY$ and $aU+cbV$, for real $c\ne0$. The axis sum of products is $5(XU+c^2YV)$ and the other sum is $10(W_++W_-)$, with $W_\pm=(X\pm cY)(U\pm cV)$. Thus the orbit identity recovers the product from just three real GEMMs.
$$
\Re(AB)=(W_++W_-)/2-(1+c^2)YV,\qquad
\Im(AB)=(W_+-W_-)/(2c).
$$
Every term keeps the left input on the left. This survives arbitrary dimensions and every real bilinear block decomposition. With $c=1/\sqrt3$ it recovers [Dai and Lim, equation (5.6)](https://arxiv.org/pdf/2207.08769#page=14). With $c=1$, keeping $XU,YV,W_+$ instead gives ordinary Gauss 3M. Both cost three real products per complex multiplication in this model.

The saving against four real GEMMs is exactly $MKN$ input-dependent real multiplications with classical inner loops. The input sums and output combinations require $O(MK+KN+MN)$ linear work. This preserves a 25% product saving for all shapes, with vanishing relative linear overhead if all three dimensions grow. At fixed narrow $N$, the $MK$ term can remain material. Against Gauss 3M the product saving is zero. The benchmark must measure the two under the same real GEMM engine.

There is a second exact comparison. The three products have total coefficient norm growth
$$
g(c)=1+c^2+(1+c^2)^{3/2}/c,\qquad c>0,
$$
where each summand is the product of the two input-vector norms and the output-vector norm. At $c=1/\sqrt3$ each of the three summands is $4/3$. For the real tensor of scalar complex multiplication the squared Frobenius norm is four and the spectral norm is one by $|zw|=|z||w|$. Taking the inner product of any rank decomposition with this tensor proves $g\ge4$. The chosen pencil therefore attains the minimum. Tensoring with a fixed real GEMM scheme multiplies this growth measure by the same factor for any choice of pencil. This is a statement about coefficients. Actual rounding error depends on the arithmetic schedule and inputs. A [separate sharp bound](product-errors.md) compares the two three-product formulas under independent product perturbations. [Native measurements](native-metal.md) include the surrounding operations.
