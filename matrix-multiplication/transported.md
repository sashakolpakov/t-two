# Retained arithmetic savings with paired and rectangular products

**For every complex square order $n\ge165$ the revised circuit costs at least 0.02% less than the best charge in the matched family below.** This includes all five square grids, both ways of packing rectangular and paired products, and a tiled remainder. Both sides have the same 179 square steps, including inexpensive order-two basis changes. At 3,072, where the [earlier coordinate change alone tied](eisenstein.md#matched-prices-and-the-broader-search), the saving against this reference is 1.0343%.

We count real scalar operations for one exact matrix product. Each addition, subtraction, multiplication and fixed nonunit scaling costs one. Copies and signs are free. The calculation includes basis changes, zero padding, transposition, reconstruction and merges. It omits memory traffic, indexing, rounding and kernel costs. The inequalities compare specified circuit prices. They give neither a lower bound on matrix multiplication nor a measured speedup.

| Reference | Complex with all grids | Real without grids |
|---|---:|---:|
| $B_0$, 35 square steps | 0.20% for $n\ge124$ | 0.30% for $n\ge28$, 0.625% for $n\ge799$ |
| $B_4$, 179 square steps | 0.02% for $n\ge165$ | 0.06% for $n\ge259$ |

**The real guarantee in this table excludes grids.** With grids, 8,192 and 65,536 tie in the real comparison. The best real circuit can avoid every map changed here. The [order-four revision](four-maps.md) resolves both ties and proves the real comparison with grids for every order from 259 through 65,536. The complex proof exploits a separate saving at grid points, including those too small to benefit from better large bases.

## What changes in the linear maps

### Reuse the original margins

Keep the [T tensor, signed blocks and boundary terms](weighted-cover.md#shared-linear-maps-and-their-prices) of the [pinned LITA generator](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/scripts/lita.py). At base order $2D$ let $t=D-2$ and let the appended index be $D$ with weight $-t$. All other weights are one. In the first signed row and column passes, sum each block separately before combining the two halves. Save the ordinary row and column sums for blocks 0 and 3. This reorders the same additions. Appending the weighted closing entry now gives the raw weighted row and column margins $r_b(i),l_b(i)$ of $X_b$ in one more addition each.

In the T notation, $Y=X+(-\rho_i+C_j,\rho_i+E_j,-C_j,-E_j)$, with
$$
 \sum w_i=2,\qquad\sum w_i\rho_i=\sum w_i(C_i+E_i)=0.
$$
The ordinary edge expression depends on its two adjusted margins only through their sum. The representatives $(R+\xi,L-\xi)$ of any fixed sum form an additive torsor. To absorb the common $2g$ in every edge, represent $R+L-2g$ by $(R-2g,L)$. Write $J=\sum w_iC_i-2g$, reusing the partial sum of the ordinary $C_i$ from the adjustment pass. Direct summation gives, at ordinary indices,
$$
 R'_0=r_0+J-2\rho_i,\qquad R'_3=r_3+J,\qquad
 L_0=l_0+2C_i,\qquad L_3=l_3-2E_i.
$$
Thus $2(Y_b(j,i)+g)-R_b(j)-L_b(i)=2Y_b(j,i)-R'_b(j)-L_b(i)$. Recover $R_b=R'_b+2g$ for boundary terms and form the closing row and column directly. The triangle weights stay in T's first slot.

### Share one difference across both directions

For an ordinary edge let $(a,b,c,f)=Y(i,j)$ and form $A=a+c$, $B=a+b$, $G=c+f$, $H=b+f$. Put
$$
 u_i=Y_1(i,i)+g,\quad \pi_{ij}=b_{ij}+c_{ji}-g,\quad
 X^*_{ij}=H_{ji}+A_{ij}+u_i,\quad Z^*_{ij}=B_{ji}+G_{ij}+u_j.
$$
Then $X^*_{ij}-Z^*_{ji}=\pi_{ji}-\pi_{ij}$. Reuse that difference with opposite signs to get both $Z^*$ values from the $X^*$ values. Three additions replace four. Keep the direct formula for the pair $\{0,1\}$ because one direction omits two triples.

Per forward map the margin additions fall from $4D(D+1)$ to $15D+2$. The latter counts $4D$ raw extensions, $4D$ closing sums, $2D$ shared offsets, $3D$ coordinate corrections, $2D$ row restorations and two sums for $J$. Scales rise from $4D+2$ to $11D+4$ in the first map and $7D+4$ in each other map. The first map alone needs $4D$ weighted off-corner boundary entries for the triangles. Ordinary edges save another $2D(D-1)+\binom D2-1$ additions per map. Output transposition adds the same charge in both circuits. Total reduction per base is
$$
 3\left(4D^2-18D-4+2D(D-1)+\binom D2-1\right)+8D.
$$

| Order 32 | Products | Additions | Fixed scales | Linear total |
|---|---:|---:|---:|---:|
| T | 14,180 | 107,845 | 5,458 | 113,303 |
| Revised | 14,180 | 103,510 | 5,672 | 109,182 |

The [map checker](transported_maps.py) counts every stage for all 28 even bases, compares dense integer margins, and checks the ordinary forms symbolically before cyclic permutation. At orders 10, 12, 14 and 16 it also checks each map and the reconstructed matrix product on dense inputs.

## Give both sides the order-two changes

We use the one-addition external changes of [Hugo Nielsen](https://hexagonmath.org/2610.00671v1). For the basis-change method see also [Schwartz and Vaknin](https://epubs.siam.org/doi/10.1137/22M1502719). Here is the variant used in the count. Read entries of the two inputs and the output test in row order as $(a,b,c,d),(e,f,g,h),(x,y,z,w)$. Form $S=c+d$, $T=f-e$, $W=y+w$, retaining $(a,b,d,S),(e,g,h,T),(x,y,z,W)$. Internally form $u=S-a$, $v=h-T$, $r=W+z$. The seven columns of these rows are the seven trilinear terms.
$$
\begin{array}{rrrrrrr}
 a&b&b-u&d&S&u&d-u\\
 e&g&h&v-g&T&v&v-e\\
 x+r&x&y&-z&W&r&r-y
\end{array}
$$
The [checker](transported.py) checks all 64 coefficients. Each internal forward map needs three additions, and transposing the third adds $7-4=3$. This gives 12 inside and three outside.

For a T base $(d,r,a)$ of side, rank and combined linear price, follow it with $j$ order-two levels. Their external changes act on tensor factors distinct from the outer base. Commute them past the base and past the other factors' internal maps, applying each once on the original input or output test. The resulting square step has parameters
$$
 (d2^j,\ r7^j,\ a4^j+4r(7^j-4^j)+3jd^2 4^j/4).
$$
Indeed $12\sum_{i<j}7^i4^{j-1-i}=4(7^j-4^j)$. The final term charges the external changes. The 35 choices with $j=0$ give $B_0$. For $B_4$ allow $0\le j\le4$ as well as the identity base $(1,1,0)$ with $1\le j\le4$. Repeat this choice at each square node. Both references keep T. The candidate always gets depth four and the revised maps. Comparing against $B_4$ removes the benefit of exclusive access to the order-two change.

## The two optimizations

Fix either reference. Write $F_R,F$ for its unbatched real and Cartesian complex prices. Use $w=1,2$ respectively and write $f$ for the appropriate table. At side $s$, set $x=\lceil s/3\rceil$, $y=\lceil s/2\rceil$, $h=\lceil s/6\rceil$. The choices are

* classical stopping at $w(2ws-1)s^2$,
* a square step $(d,r,a)$ at $rf(v)+wa v^2$ with $v=\lceil s/d\rceil$,
* Hopcroft–Kerr at $w(34xy+21x^2)+15D$, where $D=f(x)+4f(h)+wx^2$,
* for complex inputs, $H(s)=3F_R(s)+5s^2$.

Use only stopping or conversion at side one. Denote the revised unbatched tables by $V_R,V$. Allow a second complex table $E$ in the [three-point coordinates](eisenstein.md#a-three-point-tensor-with-four-additions). With $\zeta^2+\zeta+1=0$, the product of $a+\zeta b$ and $c+\zeta d$ has coordinates $(P-Q,P-R)$ with $P=ac,Q=bd,R=(a-b)(c-d)$. Thus $E$ replaces stopping and conversion by $3V_R(s)+4s^2$ and uses the revised square and rectangular steps. Converting both inputs and decoding the answer costs $9s^2$ once, including the fixed scalings involving $\sqrt3$. Converting a core is optional.

Each core may use its unbatched price or one of the three batch schedules below. Every schedule allows any integer digit length $t\ge4$, with capacity factor $q=t^3$. The grid's $R$ point products and linear prices $L,M,Z$ come from the [five grid formulas](section-total.md#what-one-weighted-grid-costs). After batching, square children use the unbatched tables. The candidate can choose Cartesian or encoded for the entire core. It uses revised real tables in either case.

Both sides choose the whole order $n$ or a core $\lceil7n/8\rceil\le s<n$ with any one tile side $1\le b\le n$. Charge the [same three rim products and merges](section-total.md#the-reference-and-the-construction). If $A=\lceil n/b\rceil,I=\lceil s/b\rceil,U=\lceil(n-s)/b\rceil$, there are $P=U(A^2+AI+I^2)$ tiles feeding $Y=A^2+U(A+I)$ outputs. Add $Pf(b)+w((P-Y)b^2+n^2)$ to the core price, using unbatched tiles. The candidate can use $\min(V(b),E(b)+9b^2)$ per complex tile independently of the core. Each reference tile has a candidate at least as cheap.

## Induction for unbatched cores

The [integer verifier](broad_cover.py) checks that every square option satisfies $0\le a\le53(r-d^2)$ and has a corresponding revised price at most $a$. Let $d_*$ be the maximum reference width. We first prove
$$
 F_R(s)-V_R(s)\ge\rho(F_R(s)+53s^2)\quad(s\ge m),
 \qquad E(s)+9s^2\le0.996F(s)\quad(s\ge161).
$$
The table gives the induction parameters and the smallest ratios observed in the two finite checks. Real ratios use the parenthesized denominator. Complex ratios use $(F-E-9s^2)/F$. Both are rounded down to millionths.

| Reference | $d_*$ | $m$ | $\rho$ | Real check through | Real minimum | Complex check through | Complex minimum |
|---|---:|---:|---:|---:|---:|---:|---:|
| $B_0$ | 64 | 700 | 0.01 | 44,736 | 10,172 | 10,240 | 9,216 |
| $B_4$ | 1,024 | 257 | 0.00096 | 262,144 | 968 | 163,840 | 5,659 |

Above $d_*(m-1)$ every real child has side at least $m$. Follow a minimizing branch of $F_R$. Classical stopping loses to one Winograd step with classical leaves by the [same direct inequality](weighted-cover.md#a-difference-bound-with-a-quadratic-allowance). For square steps $53(rv^2-s^2)\ge av^2$. For the rectangular step the child area exceeds $s^2$ by at least $21x^2$, while the linear price is at most $104x^2$. In each case the child allowances cover the parent and its linear price.

For the complex induction simultaneously bound $E(s)+9s^2$ by $0.996H(s)$, automatic on the finite range since $F\le H$. Above $160d_*$ all children have side at least 161. If the real optimizer costs $\sum F_R(a_i)+A$, follow the same branch in $E$ with map cost at most $2A$. Applying the bound with $H$ at its children gives
$$
 E(s)\le2.988\sum_i F_R(a_i)-4.02\sum_i a_i^2+2A.
$$
Since $\sum_i a_i^2\ge s^2$, this proves the $H$ bound at $s$. To follow any other winning complex branch with map cost $2A$, use the $F$ bound on the children. It suffices that $9(\sum_i a_i^2-s^2)\ge0.008A$, already implied by the area estimates.

Write $s^+=\lfloor8s/7\rfloor+1$. We also have $F_R(s^+)\le1.6F_R(s)$ for $s\ge m$ and $F(s^+)\le1.9F(s)$ for $s\ge16$. Check up to $md_*$ and $16d_*$ respectively. Above these cutoffs follow the minimizing branch. The relation $7s^+\le8s+7$ survives simultaneous ceiling division, so a child of side $a$ grows to at most $a^+$. Linear charges grow by at most $(8/7+1/a_{\min})^2$ using the corresponding lower cutoff $a_{\min}=m$ or 16. For a complex conversion use the real growth bound, available there since $16d_*\ge m$.

Keeping the optimizing rim, a real unbatched core $s\ge m$ saves at least $\rho F_R(n)/1.6$, and a complex unbatched core $s\ge161$ saves at least $0.002F(n)$. These whole-order prices upper-bound the optimized bills. The verifier exhausts real rim choices for the remaining orders 28–798 and 259–292 respectively. The complex check at 124–182 and 165–182 uses the feasible candidate $\min(F,E+9s^2)$ for core and tiles. The eliminations below show that in this small range the reference can always choose an unbatched core. At $n\ge183$ every eligible core has $s\ge161$.

## How to pay for an optimized batch

In the rest of the proof keep an optimal reference core $s$ and its rim. To bound the *whole* bill, one may also extend any feasible schedule from $s$ to $n\le8s/7$, omitting the rim. All batch inequalities involving $t$ use polynomials of degree at most nine on the indicated progressions. The verifier computes the first ten forward differences of orders zero through nine at the starting point. Their nonnegativity proves the inequalities by Newton expansion.

### Paired real products

Let $p=12$ or 14 and $u=\lceil s/2\rceil$, $k=\lceil u/q\rceil$. Split two of the three Cartesian real products at order two and pack $p$ of the resulting 14 terms into a grid. The full core price is
$$
 RF_R(k)+(L+M+Z)k^2+(14-p)F_R(u)+30u^2+F_R(s)+5s^2.
$$
For $s\le699$, the batch costs at least $pF_R(u)$. Check $4\le t\le7$ at every $k\le\lceil350/q\rceil$ against $pF_R(\min(350,kq))$. For $t\ge8$ use $k=1$ and the polynomial test against $pF_R(350)$. Two independent Winograd steps are therefore at least as cheap, and $H(s)$ can use them.

For $s\ge700$ **stay in Cartesian coordinates**. Replacing the third real product alone saves $\rho(F_R(s)+53s^2)$ or more. The optimized whole price is at most
$$
 F(n)\le3F_R(n)+5n^2\le4.8(F_R(s)+53s^2).
$$
Thus the fraction saved is at least $\rho/4.8$, giving 0.2% against $B_0$ and 0.02% against $B_4$. This case is the reason for the smaller matched guarantee. The extra encoded pairing option in the price table replaces $5s^2$ by $4s^2$ before charging conversion. It is unnecessary for the proof.

### Square groups

Choose a projected 12 or 14, weighted 23 or 24, or centered 24 grid, with group size $p$. For a square step $(d,r,a)$ with $r+1\ge p$, let $v=\lceil s/d\rceil$, $k=\lceil v/q\rceil$, $A=L+M+Z$. Charge $2av^2$ and group the $r$ terms into full batches costing $J(t,k)=RF(k)+2Ak^2$ each. The remainder uses the cheaper of single products at $F(v)$ or one zero-filled batch. When $r<p$, one batch or the unbatched fallback suffices.

* For $v\le64$ verify $J(t,1)\ge pF(64)$ on both parities starting at four and five. Each eligible $d$ is at least three, so this eliminates every square grid through $s=182$.
* For $k=1$ check $J(t,1)\ge pF(t^3)$ for $4\le t\le25$. For $t\ge26$ check $J(t,1)\ge J(\lceil t/2\rceil,8)$ on all four residue classes modulo four. The latter has sufficient capacity. Taking the least digit length among minimizers eliminates the unit case even if rounding down the new point size still gives one.

For every $j\ge2$, the finite check through 160 and the complex induction above give $0.9962F(j)-E(j)\ge0.296j^2$. Using growth from 16 and direct checks below 16 gives
$$
 F(j)-E(j)\ge0.002F(j^+)+0.296j^2,\qquad j^+\le1.5j.
$$
Extend the same groups to $n$ with $v'=\lceil n/d\rceil\le v^+$ and point side at most $k^+$. Convert the core at $s$. Each single saves at least $0.002F(v')$. Each grid point covers $0.002F(k^+)$ plus $0.296k^2$. For $g$ batches, these extra terms pay for $9s^2$ and 0.2% of the enlarged linear charges if
$$
 g(2960R-90A)\ge(90000d^2+90a)t^6.
$$
This uses $s\le dv\le dkq$ and the two enlargement ratios at most 1.5. Verify the inequality on both parities for each eligible square step with $g=\max(1,\lfloor r/p\rfloor)$. Its positive right side also covers a larger number of batches.

### Rectangular points with the same recursion on both sides

The format $(i,j,i)$ multiplies an $i\times j$ matrix by a $j\times i$ matrix. Put $m=\lceil i/2\rceil$, $\ell=\lceil j/2\rceil$ and $A=8m\ell+7m^2$. The four input additions per slot and seven output additions of Winograd give this linear cost. Write $W,P,U$ for real, Cartesian and encoded point prices. A subscript $c$ means evaluation at $(m,\ell)$. Drop the recursive option at $i=1$.
$$
\begin{aligned}
 W &=\min((2j-1)i^2,\ 7W_c+A),\\
 P &=\min((8j-2)i^2,\ 3W+2ij+3i^2,\ 7P_c+2A),\\
 U &=\min(3W+2ij+2i^2,\ 7U_c+2A).
\end{aligned}
$$
These prices are nondecreasing in each dimension. For $2\le i\le j\le\lceil3i/2\rceil$, put $i'=\lceil8i/7\rceil$, $j'=\lceil8j/7\rceil$. We claim
$$
 P(i,j)-U(i,j)\ge0.002P(i',j')+\gamma i^2,\qquad
 \gamma=\begin{cases}0.5&i<10,\\0.23&i\ge10.\end{cases}
$$
Check every pair with $i\le95$. The smallest residual $(P-U-0.002P(i',j'))/i^2$ rounded down to four places is 0.2384 at $(29,43)$.

For $i\ge96$ the real classical branch loses to Winograd with classical children by at least $m\ell(2m-36)$, by substituting $i\ge2m-1$, $j\ge2\ell-1$. Cartesian direct stopping costs at least the three-real choice since $ij\ge i+j$. If $P$ uses three real products, compare to seven Cartesian children, each of which can use three real products. We have
$$
 P-7P_c-2A\ge A+2ij+3i^2-7(2m\ell+3m^2)
 \ge 2m(\ell-m)-16m-4\ell+5\ge-22m.
$$
If $P$ takes the complex split, the left side is zero. In either case split $U$ into seven encoded children. The child pair still lies in the stated range, and the children of $i',j'$ fit the enlarged child pair. The enlarged linear charge times 0.002 is at most $0.009A\le0.009\cdot23m^2$. The child area savings left after paying $\gamma i^2$ cover both this and the shortfall since
$$
 (3\cdot0.23-0.009\cdot23)m^2\ge22m\qquad(m\ge48).
$$

### Rectangular groups

For $p=12,14$ let $i=\lceil x/q\rceil$, $j=\lceil y/q\rceil$. The complex reference price is
$$
 2(34xy+21x^2)+(15-p)D+RP(i,j)+2((L+M)ij+Zi^2),
 \quad D=F(x)+4F(h)+2x^2.
$$
For $i=1$ we have $j=1$ or 2. Through $t=25$ compare the grid to $pD$ at the maximum side $\min(3,2j)t^3$. The grid costs at least as much. From $t=26$ check that the grid at $\lceil t/2\rceil$ with points at most $(8,8j,8)$ costs no more, on all four residue classes. Choose the least digit length among minimizers as above. This eliminates rectangular grids through $s=182$.

Otherwise $2\le i\le j\le\lceil3i/2\rceil$. Convert the core and bound the whole bill by extending the same grid to $n$. Enlarged dimensions fit $i',j'$ above. The enlarged $x,y,h$ fit $x^+,y^+,h^+$. Each unbatched $D$ saves at least 0.2% of its enlarged price by the square point inequality, since even $0.296x^2$ covers the extra $0.004(x^+)^2$. For $i\ge10$ we have $x\ge0.9iq$ and $h\ge x/2\ge161$. The stronger unbatched induction then leaves at least
$$
 9(x^2+4h^2)-0.004(x^+)^2\ge14 i^2q^2
$$
from one such $D$, always present because $p\le14$.

Conversion costs at most $81i^2q^2$. The enlarged outer linear price times 0.002 is at most $0.002\cdot178(1.5iq)^2<i^2q^2$. For the enlarged grid maps use $j'\le2i$ and $i'\le1.5i$, improving to $i'\le1.25i$ for $i\ge10$. After paying the enlarged point costs by the point inequality, the remaining obligations reduce to
$$
\begin{aligned}
 5000R-120(L+M+Z)&\ge820000t^6 &&(i<10),\\
 2300R-100(L+M+Z)&\ge680000t^6 &&(i\ge10).
\end{aligned}
$$
Both pass the polynomial test from $t=4$ for both grids. This finishes the four possible core cases, including the option of leaving the rim unchanged.

## Practical orders

All numeric columns count real operations, except the percentage columns. The following searches optimize the same grids, digit lengths, point recursions and rim choices. The third price column adds the three-point coordinates to $B_4$ while retaining T. The last two columns compare the final count with $B_4$ and with that intermediate version respectively.

| Complex order | $B_0$ | $B_4$ | $B_4$ + coordinates | Revised | Saved vs $B_4$ | Extra from maps |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 59,878,784 | 59,878,784 | 59,561,088 | 59,033,600 | 1.4115% | 0.8856% |
| 512 | 402,868,736 | 397,816,832 | 393,823,488 | 391,713,536 | 1.5342% | 0.5358% |
| 1,024 | 2,754,950,144 | 2,698,199,552 | 2,663,168,256 | 2,654,728,448 | 1.6111% | 0.3169% |
| 2,048 | 19,024,126,976 | 18,487,498,496 | 18,263,074,560 | 18,229,315,328 | 1.3965% | 0.1848% |
| 3,072 | 58,028,657,778 | 56,851,338,960 | 56,339,307,216 | 56,263,348,944 | 1.0343% | 0.1348% |
| 4,096 | 126,801,958,624 | 124,418,138,080 | 124,418,138,080 | 124,316,860,384 | 0.0814% | 0.0814% |
| 4,608 | 182,447,527,968 | 176,067,790,992 | 174,614,031,504 | 174,430,946,448 | 0.9297% | 0.1049% |
| 6,144 | 374,677,763,040 | 373,914,132,192 | 367,757,504,864 | 367,689,986,400 | 1.6646% | 0.0184% |
| 8,192 | 835,232,807,680 | 828,847,594,752 | 821,654,588,288 | 821,452,032,896 | 0.8923% | 0.0247% |
| 12,288 | 2,458,868,630,400 | 2,451,811,837,056 | 2,426,835,549,824 | 2,426,565,475,968 | 1.0297% | 0.0111% |
| 16,384 | 5,456,451,178,496 | 5,426,989,501,952 | 5,350,361,947,136 | 5,349,551,725,568 | 1.4269% | 0.0151% |
| 32,768 | 36,920,003,554,304 | 36,920,003,554,304 | 36,343,724,602,880 | 36,295,605,037,568 | 1.6912% | 0.1324% |
| 65,536 | 225,917,226,046,592 | 225,917,226,046,592 | 222,035,964,694,784 | 222,035,964,694,784 | 1.7180% | 0.0000% |

At 3,072 the old paired plan wins for $B_0$. The matched $B_4$ reference chooses unbatched recursion. Three-point coordinates remove 512,031,744 more operations there, and changing the maps removes another 75,958,272. At 4,096 the candidate keeps Cartesian coordinates and improves a paired plan. At 6,144 it uses an encoded rectangular grid. At 65,536 all the complex improvement over $B_4$ comes from the coordinate option.

### Real inputs including grids

Here both sides use the real $W$ at rectangular points. Paired packing of two real components of a complex product does not apply.

| Real order | $B_0$ | $B_4$ | Revised | Saved vs $B_4$ |
|---:|---:|---:|---:|---:|
| 256 | 20,864,192 | 20,420,928 | 20,420,928 | 0.0000% |
| 512 | 137,907,968 | 135,382,016 | 134,327,040 | 0.7793% |
| 1,024 | 932,790,272 | 904,414,976 | 900,195,072 | 0.4666% |
| 2,048 | 6,399,269,888 | 6,155,508,992 | 6,138,629,376 | 0.2742% |
| 3,072 | 19,815,705,600 | 18,934,717,680 | 18,896,738,544 | 0.2006% |
| 4,096 | 44,273,841,152 | 42,377,542,400 | 42,310,023,936 | 0.1593% |
| 4,608 | 61,307,355,136 | 58,653,874,224 | 58,562,331,696 | 0.1561% |
| 6,144 | 130,968,634,160 | 130,371,711,488 | 130,270,433,792 | 0.0777% |
| 8,192 | 281,015,462,784 | 281,015,462,784 | 281,015,462,784 | 0.0000% |
| 12,288 | 843,927,062,720 | 841,055,720,384 | 840,920,683,456 | 0.0161% |
| 16,384 | 1,870,729,934,848 | 1,859,352,142,336 | 1,858,947,031,552 | 0.0218% |
| 32,768 | 12,600,575,498,752 | 12,562,264,221,184 | 12,559,428,445,696 | 0.0226% |
| 65,536 | 81,599,284,563,520 | 81,599,284,563,520 | 81,599,284,563,520 | 0.0000% |

At both 8,192 and 65,536 the real optimizer uses the unchanged order-four, rank-48 outer formula. The first uses a 12-row grid with $t=8$ and point side four. The second uses 24 weighted rows with $t=14$ and point side six. Neither plan touches the revised margins. Improving only those margins would leave these particular circuits unchanged.

## Reproduction

Use standard-library Python 3.11 or later in this directory. The first command accepts a local copy of the pinned source and verifies its SHA-256. Omitting the source argument fetches that revision. The other checks run offline. Run them separately to keep memory use low.

~~~sh
python3 -B -S transported_maps.py --source /path/to/lita.py
python3 -B -S transported.py
python3 -B -S broad_cover.py 0
python3 -B -S broad_cover.py 4
python3 -B -S broad_prices.py
~~~

The [proof verifier](broad_cover.py) uses integer inequalities. The [price reporter](broad_prices.py) accepts positional orders up to 65,536. It enumerates all $t=4,\dots,42$. From 41 on every point has side one, so the polynomial test for nondecreasing point counts and linear charges at step two covers the infinite tail. At fixed $t$, square grid charges change only when a multiple of $q$ is crossed. For rectangular grids the corresponding endpoints are multiples of $2q$ or $3q$. A suffix minimum over endpoints suffices because the prices are nondecreasing within each schedule. For each winning side the reporter re-enumerates its plans directly and checks agreement. The [rim minimizer](weighted_cover.py) uses the batched price only for the core and bounds tiles from below by their area and number of inner slices. Printed percentages are rounded only after minimizing the integer costs.
