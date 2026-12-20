# One common origin for three real products

**A change of coordinates saves at least 0.2% of the real arithmetic for every complex square order from 243**, even when the reference optimizes over five square batching formulas and arbitrary digit lengths from four onward. For the unbatched recursion the guarantee rises to **0.5% from 851**. Both comparisons start and end in Cartesian coordinates. Both charge the same real arithmetic, reweighted LITA maps, padding, rectangular recursion and optional tiled remainder. A one-time change of coordinates costs nine real operations per entry across the two inputs and output.

A broader search that also packs rectangular products and pairs of real products gives an extra 0.7349% at 4,096 and 1.2755% at 8,192. It gives a **tie at 3,072**. The uniform square-batch theorem does not cover these two additional ways of packing. All counts concern exact arithmetic with real constants including $\sqrt3$. Memory traffic, finite-precision accuracy and GPU performance remain open.

The [extended proof](transported.md) includes paired and rectangular schedules by combining this coordinate change with revised real maps. It resolves the 3,072 tie for that larger construction. The results below isolate the earlier coordinate change.

## A three-point tensor with four additions

Choose an origin on a three-point cyclic torsor. Label its points $0,1,2$ in that order. A zero-sum function on the torsor has two free values. Use the following three functions, with the last one testing the output coordinates.
$$
 U=(a,-b,b-a),\qquad V=(c,-d,d-c),\qquad W=(x+y,-x,-y).
$$
The diagonal contraction $\sum_j U_jV_jW_j$ is invariant under a common relabeling of the three slots. It is
$$
 x(ac-bd)+y(ad+bc-bd).
$$
The two coefficients are the coordinates of $(a+\zeta b)(c+\zeta d)$ in the basis $(1,\zeta)$, with $\zeta=(-1+i\sqrt3)/2$ and $\zeta^2+\zeta+1=0$. Keep $U,V$ in order. The same expansion works for noncommuting blocks. Taking $x,y$ as formal output tests gives the circuit
$$
 P=ac,\qquad Q=bd,\qquad R=(a-b)(c-d),\qquad
 (u,v)=(P-Q,P-R).
$$

The zero-sum constraint supplies the third direction in each slot for one addition. Transposing the third map costs two output differences. Hence the internal price is **three real matrix products, two input differences and two output differences**. The usual Cartesian three-product formula uses five sums or differences. Both formulas use the same number of real products.

For each Cartesian input $X+iY$ form $h=Y/\sqrt3$, $a=X+h$, $b=2h$. Decode $u+\zeta v$ as $(u-v/2)+i(\sqrt3/2)v$. The input cost is three operations per entry for each matrix and the output cost is three. The real-coefficient maps in the [reference](section-total.md#the-reference-and-the-construction) commute with these coordinate changes. A core of order $n$ can pay $9n^2$ once and distribute the four-operation formula across many inner products. A single isolated use at the root would waste $8n^2$ operations.

For any fixed decomposition with this switch at square leaves of sides $m_j$, the net reduction over the Cartesian three-product version is exactly $\sum_j m_j^2-9n^2$ when all other charges are identical. At order 256 one LITA-32 level above order-eight leaves gives $14180\cdot64-9\cdot256^2=317696$ operations saved. This equality explains the effect before either side reoptimizes.

Changing basis around a recursion is an established technique. Related examples include [Schwartz and Vaknin](https://epubs.siam.org/doi/10.1137/22M1502719) and [Nielsen's order-two transforms](https://hexagonmath.org/2610.00671v1). Here the basis acts on the two real coordinates of each complex entry. The same square bases, including the 15-addition Winograd step, appear on both sides. No priority claim is needed for the three-product identity.

## A sharp local obstruction

Consider separated rank-three bilinear multiplication of complex scalars over the reals. Allow arbitrary invertible real coordinates for the two inputs and the output. Within the three linear maps count each addition, subtraction and nonunit fixed scaling once. Copies and signs are free. The coordinate conversions are charged separately.

1. **Four is minimal internally.** In each of the three slots every pair of the three linear factors must be independent. Otherwise a nonzero vector killing the pair would leave a contraction of rank at most one. All nonzero contractions of the complex product tensor have rank two, including output tests by the nondegenerate scalar pairing. Thus each input needs at least one addition. Each output coordinate must involve at least two products and the outputs are independent. They require at least two additions.
2. **The equality case needs an irrational change from Cartesian coordinates.** With four internal operations there is no spare scaling. Transposing the two output additions costs one addition because all three products are used. Each forward slot therefore has two signed coordinates and a signed sum of them, in some order. After relabeling and sign choices, the trilinear form has terms $x_1y_1z_1$, $x_2y_2z_2$ and $(x_1+x_2)(y_1+y_2)(z_1+z_2)$ with independent signs $i,j,k$. Any two of the original three directions form a unimodular basis, so one can align the orders over the rationals. Contracting the first slot gives a two-by-two matrix with determinant
$$
 ik x_1^2+(ij+ik+jk)x_1x_2+jk x_2^2 .
$$
The discriminant is $5$ or $-3$. Definiteness forces $-3$. In Cartesian coordinates the discriminant is $-4$. Under invertible rational changes in the three slots the discriminant is multiplied by a rational square, which cannot connect these values.
3. **Nine is minimal for three independent, separately executed conversions attaining four internally.** In each slot the determinant of a Cartesian contraction is proportional to the sum of two squares. In the actual two internal coordinates the definite form is proportional to $u^2\pm uv+v^2$, since the three directions are the two axes and their signed sum. Consequently the two rows of that forward conversion have equal Euclidean lengths and absolute cosine $1/2$. Indeed for conversion matrix $B$ one has $B^\top H B$ proportional to the identity, with $H$ having diagonal 1 and off-diagonal $\pm1/2$. Thus $BB^\top$ is proportional to $H^{-1}$. Two gates cannot produce such rows. With two sums the matrix would be rational. With only scales the rows stay on axes. With one sum and one scale, a dense output and a single-axis output are necessary. Scaling the sum leaves its direction at 45 degrees. Scaling a single coordinate before the sum makes the sum strictly longer than either operand, and strictly longer than the other unscaled unit axis. A sum of the unscaled coordinates also has angle 45 degrees to either axis. This exhausts the two-gate cases. An invertible two-input two-output circuit transposes with the same or smaller charge, so the same lower bound applies to the final decoder.

These statements allow neither fusion of the conversions with other arithmetic nor pre-encoded inputs. The noncommuting block lift uses the scalar identity. The local argument gives no lower bound on general matrix multiplication complexity.

## The common unbatched reference

Use the exact [T recursion and rim charge](section-total.md#the-reference-and-the-construction). Write $F_R,F$ for its real and complex prices *before* the rim. Both minimize over classical stopping, 35 square bases and the Hopcroft–Kerr branch. For complex inputs the Cartesian three-product option $H(n)=3F_R(n)+5n^2$ is available at every square node.

Let $E(n)$ be the best price with inputs and output already in the new coordinates. Its terminal option is $3F_R(n)+4n^2$. Its other options for $n>1$ are exactly the following, with $m=\lceil n/d\rceil$, $x=\lceil n/3\rceil$, $y=\lceil n/2\rceil$ and $h=\lceil n/6\rceil$.
$$
 r E(m)+2a m^2,\qquad
 15(E(x)+4E(h))+2(34xy+36x^2).
$$
Here $r,a$ are rank and combined linear price of a square base of order $d$. The ordinary candidate price is $V(n)=\min(F(n),E(n)+9n^2)$. Both sides can apply one rim, using $F$ or $V$ respectively at the core and each tile. The candidate can convert a core while keeping the tiles in Cartesian coordinates.

| All complex orders from | 138 | 163 | 243 | 287 | 391 | 444 | 632 | 851 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unbatched saving | 0.01% | 0.10% | 0.25% | 0.30% | 0.35% | 0.40% | 0.45% | 0.50% |

Each margin fails one order earlier for the stated pair of recursions. At 137 both choose a 136 core and unit tiles for 11,562,148 operations. At 850 the saving is 0.4572%.

### Simultaneous induction

Set $\delta=0.0095$ and $M=3401$. The [integer verifier](eisenstein.py) checks both
$$
 E(n)+9n^2\le(1-\delta)H(n),\qquad
 E(n)+9n^2\le(1-\delta)F(n)
$$
for every $M\le n\le64(M-1)=217600$. For larger $n$, every child side is at least $M$. Classical stopping loses to one Winograd step with classical leaves at those orders, by the [square comparison](weighted-cover.md#a-difference-bound-with-a-quadratic-allowance).

First follow an optimizing real branch for $F_R$. Write its price as $\sum_j F_R(m_j)+A$, counting repeated children. The same branch in $E$ has linear price $2A$. The first inequality at each child gives
$$
 E(n)\le3(1-\delta)\sum_j F_R(m_j)-(4+5\delta)\sum_j m_j^2+2A .
$$
Both square and rectangular branches have $\sum_j m_j^2\ge n^2$, and $2\le3(1-\delta)$. This proves the first inequality at $n$.

For the second inequality the Cartesian three-product branch now follows immediately. For any other optimizing branch the map charges coincide. The child conversion allowances pay the parent allowance and the required fraction of the map charge provided
$$
 9\left(\sum_j m_j^2-n^2\right)\ge 2\delta A .
$$
For a square use $a\le53(r-d^2)$ from the checked base table. For a rectangular branch the difference of areas is at least $21x^2$ and $A\le104x^2$. This proves the induction.

For $n\ge3886$ any eligible core $s$ satisfies $s\ge M$. The [growth inequality](weighted-cover.md#an-optional-rim-on-both-sides) gives $F(n)\le1.9 F(s)$. Keep the reference's best split and change its core. The saving is at least $\delta F(s)$, hence at least $0.5\%$ of the full optimized price. Below 3886, the verifier accepts an order if every core difference already covers the target fraction of $F(n)$. Otherwise it computes the two optimized rim prices. It also computes them at each preceding order, for 867 exact pairs in total.

## Stronger reference with square batches

Let $U(s)$ minimize $F(s)$ and the following square schedules. Choose one of the projected 12 or 14, weighted 23 or 24, or centered 24 formulas of size $p$, a [square base](section-total.md#the-reference-and-the-construction) of rank $r\ge p-1$, and integers $t\ge4$, $k\ge1$. Put $q=t^3$, $v=\lceil s/d\rceil$ and require $v\le kq$. Form full groups of $p$ terms and choose either ordinary products or a zero-filled batch for the last incomplete group. For $r<p$ use one zero-filled batch or fall back to ordinary multiplication. Write $g$ for the number of batches, $z$ for the number of single products, $R$ for the point count per batch and $L$ for its **combined** linear cost. A batched core costs
$$
 2a v^2+g\big(R F(k)+2Lk^2\big)+zF(v).
$$
Allow one optional outer rim with ordinary $F$ tiles, optimized over all legal sides and tile sizes. On the candidate side keep these options and permit replacing $F$ by $E$ inside a batched core at a cost of $9s^2$ for the complete conversion. The unbatched core and tiles can use $V$. This is one square batching stage with arbitrary integer padding for the grid. All child recursions and the rectangular branch of $F$ remain available. A simultaneous batch of rectangular terms or of two real components is outside this theorem.

**Claim.** The candidate saves at least 0.2% of this optimized price at every $n\ge243$.

### Eliminate two cases

The [square-batch verifier](eisenstein_square.py) uses the same integer map polynomials as the [total arithmetic proof](section-total.md). An inequality polynomial of degree at most nine on an arithmetic progression follows from nonnegative initial forward differences through order nine, by the Newton expansion. All progressions below use this test, with separate parities where needed. Write $J(t,k)=R(t)F(k)+2L(t)k^2$ for a fixed formula.

* If $v\le169$, each batch costs at least $pF(v)$. For $t=4,5$ check $k=1,2,3$ against $pF(\min(169,kt^3))$. Larger $k$ only increase the price. From $t=6$ verify $J(t,1)\ge pF(169)$ on each parity. The verifier repeats these tests with $E$ in place of $F$ to cover both sides. Hence the ordinary option suffices. In particular, for all $n\le505$ the reference coincides with the unbatched one because $d\ge3$. The 0.25% result from 243 covers this range.
* For $k=1$ and $4\le t\le24$, check $J(t,1)\ge pF(t^3)$. At larger lengths verify $J(t,1)\ge J(\lceil t/2\rceil,8)$ on the four residue classes modulo four, which fix both parities. The new capacity $8\lceil t/2\rceil^3$ is sufficient. An optimizer can therefore use the ordinary branch or a batched one with $k\ge2$ and $v\ge170$.

### Pay for the best remainder even when it changes the plan

For every $j\ge2$,
$$
 0.996 F(j)-E(j)\ge0.296j^2.
$$
The verifier checks this through 3400 with equality at 29. Above that, use the simultaneous induction. Write $j^+=\lfloor8j/7\rfloor+1$. The growth inequality for $j\ge16$ and direct integer checks for $2\le j<16$ give
$$
 F(j)-E(j)\ge0.002 F(j^+)+0.296j^2,\qquad j^+\le1.5j .
$$

Take an optimal reference core $s$ for $n\ge506$, including $s=n$ if no rim was chosen. Then $s\ge443$. If it is unbatched, the verifier and induction give $F(s)-V(s)\ge0.004 F(s)$. This covers $0.002 F(n)$ by the growth inequality.

Otherwise use a batched optimizer after the eliminations above. The same outer base and groups can cover the **whole** order $n$ at block side $v'=\lceil n/d\rceil\le v^+$ and point side $k^+$. Indeed $v'\le\lceil8v/7\rceil\le k^+q$. This whole-order charge upper-bounds the optimized price with a rim.

Convert only the core $s$ and leave all its rim tiles unchanged. Each single product saves at least $0.002 F(v')$. Each of the $gR$ points saves $0.002 F(k^+)$ plus at least $0.296k^2$. The remaining obligation is the conversion $9s^2$ and 0.2% of the two enlarged linear charges. Since $v\le kq$, $s\le dv$ and both enlargement ratios are at most 1.5, it suffices that
$$
 g(2960R-90L)\ \ge\ (90000d^2+90a)t^6.
$$
This follows by multiplying the desired bound by $10000/k^2$. The verifier checks the displayed inequality with $g=\max(1,\lfloor r/p\rfloor)$ for each of 34 eligible bases and all five formulas, on both parities from $t=4$. Its positive right side also covers larger $g$. This proves the 0.2% claim. At 242 the two methods reduce to the unbatched comparison and the saving is only 0.1775%.

## Matched prices and the broader search

The first two numeric columns optimize the unbatched recursions with their rim choices. The next two allow the [same finite batch search](section-total.md#how-much-does-changing-the-grid-buy) on both sides, including paired and rectangular batches. They use $4\le t\le24$ and the listed padded and rounded-down sides. The last column measures the extra reduction from admitting the new coordinates in that broader menu.

| Complex order | Unbatched before | Unbatched after | Broader before | Broader after | Extra in broader menu |
|---:|---:|---:|---:|---:|---:|
| 256 | 59,878,784 | 59,561,088 | 59,878,784 | 59,561,088 | 0.5306% |
| 512 | 402,868,736 | 398,875,392 | 402,868,736 | 398,875,392 | 0.9912% |
| 1,024 | 2,754,950,144 | 2,719,918,848 | 2,754,950,144 | 2,719,918,848 | 1.2716% |
| 2,048 | 19,024,126,976 | 18,750,596,352 | 19,024,126,976 | 18,750,596,352 | 1.4378% |
| 3,072 | 58,972,001,280 | 58,089,906,432 | 58,028,657,778 | 58,028,657,778 | 0% |
| 4,096 | 132,126,792,704 | 130,098,832,128 | 126,801,958,624 | 125,870,052,802 | 0.7349% |
| 4,608 | 182,447,527,968 | 179,332,762,464 | 182,447,527,968 | 179,332,762,464 | 1.7072% |
| 6,144 | 394,876,355,072 | 389,338,994,176 | 374,677,763,040 | 368,472,029,024 | 1.6563% |
| 8,192 | 863,932,007,936 | 851,667,354,112 | 835,232,807,680 | 824,579,719,040 | 1.2755% |
| 16,384 | 5,772,082,079,744 | 5,684,417,563,648 | 5,456,451,178,496 | 5,373,117,532,160 | 1.5272% |
| 32,768 | 39,302,806,654,976 | 38,681,907,284,992 | 36,920,003,554,304 | 36,343,724,602,880 | 1.5609% |
| 65,536 | 270,712,574,971,904 | 266,337,288,352,768 | 225,917,226,046,592 | 222,035,964,694,784 | 1.7180% |

The broader candidate keeps the old minimum, the new unbatched minimum and the result of converting once around a complete grid search. The last option pays $9n^2$, even when a rim is present. It uses $E$ in all square subproblems and replaces the paired root's $5n^2$ by $4n^2$ inside the conversion. A rectangular point of format $(i,j,i)$ uses three real classical products and $2ij+2i^2$ additions. Thus the encoded point price is $3(2j-1)i^2+2ij+2i^2$. The direct Cartesian four-product point price is available only in the unchanged menu.

At 3,072 pairing two real products ahead of the grid costs 58,028,657,778, beating the best tested converted circuit by 61,248,654 operations. At 4,096 the earlier paired plan remains attractive, but a converted rectangular 14-row grid wins. At 6,144 both searches choose the same rectangular grid with 14 rows, $t=8$ and $i=4$. This last comparison isolates the coordinate change at a fixed outer schedule.

## Reproduction

From this directory with standard-library Python 3.11 or later, run the following commands separately.

~~~sh
python3 -S eisenstein.py
python3 -S eisenstein_square.py
python3 -S eisenstein_batches.py
~~~

The [first verifier](eisenstein.py) checks the three-point contraction, the discriminants, the Cartesian basis products and dense noncommuting products over integer pairs representing $\mathbb Z[\sqrt3]$. It computes each input at three times its true scale, so the numerator after decoding is eighteen times the Cartesian answer. It then proves the unbatched thresholds. The [second](eisenstein_square.py) repeats the induction and rim checks, then checks the square-batch polynomials. The [third](eisenstein_batches.py) prints the broader comparisons and the chosen plans. Both price reporters accept positional matrix orders. The proof comparisons use integer inequalities throughout.
