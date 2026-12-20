# Sharing recursive maps on four-term tensor paths

A child multiplication normally decodes all of its outputs before the parent adds them. If two children feed the same test wire, their raw product vectors can be added first. A path of four terms gives one such pair in the output and one in **each** input. This makes the saving independent of the split of the child's linear work among its three slots.

## What is proved

The reference $H$ optimizes the [179 square steps](transported.md), including all 28 even [LITA bases](weighted-cover.md) from 10 to 64, with **both** linear-map improvements below. It also has classical stopping, Hopcroft–Kerr recursion, complex coordinate changes and an optional tiled border. It evaluates the child products independently. The path circuit $J$ can share child maps within a path. It has no grids. The combined construction also permits the previously developed [torsor grids](cycle-savings.md). All comparisons in the table use the same $H$.

| Saving in total real operations | Every real order from | Every complex order from | Construction |
|---|---:|---:|---|
| 0.10% | 496 | 148 | Paths |
| 0.25% | 991 | 496 | Paths |
| 0.50% | 7,426 | 3,970 | Paths |
| 0.50% | 3,334 | 3,334 | Paths and grids |
| 1% | 5,959 | 3,688 | Paths and grids |
| 3% real, 5% complex | 98,304 | 98,304 | Grids |
| 6% real, 8% complex | 131,072 | 131,072 | Grids |
| 8% real, 11% complex | 262,144 | 262,144 | Grids |

The bounds have no upper cutoff. Paths alone save at least **0.25% at every multiple of 128 from 384**, in both fields. Allowing grids gives at least **3.5% at every power of two from 2,048**. The two orders just below the first thresholds tie. At real order 495 both prices are 126,317,985. At complex order 147 both are 13,689,315. At real order 5,958 the combined finite menu saves 0.999457%, just below 1%.

A charge counts one per real addition, subtraction, product or fixed nonunit scale. Signs and copies are free. Padding is charged at full size. Slots start and end in the specified coordinates, including Cartesian inputs and output for complex multiplication. All output assembly is charged. These upper bounds compare exact arithmetic for one dense product against a specified recursion. The test does not establish minimum rank, a better exponent, floating-point accuracy or a hardware speedup.

## A path and a change of its paired bases

Use the notation of the [shifted margins](transported.md#reuse-the-original-margins) for the [pinned LITA formulas](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/scripts/lita.py). At base order $b=2D$, take ordinary indices $i\ne j$ in $\{0,\ldots,D-1\}$. For $(a,b',c,f)=Y(i,j)$ put
$$
 A=a+c,\qquad B=a+b',\qquad C=c+f,\qquad E=b'+f.
$$
Write $u_i=Y_1(i,i)+g$, $\pi=b'_{ij}+c_{ji}-g$ and
$$
 X=E_{ji}+A_{ij}+u_i,\qquad Z=B_{ji}+C_{ij}+u_j.
$$
Suppress $ij$ on an unmarked form. Let $h_l=2Y_l(j,i)-R'_l(j)-L_l(i)$ with $R'_l=R_l-2g$ for $l=0,3$. A triple denotes the tensor product of its three forms. Except for $(0,1)$, we can order the four triples as
$$
 (-C,E,h_3),\quad(C,\pi,X),\quad(Z,\pi,-A),\quad(h_0,B,A).
$$
There are also the two simultaneous cyclic rotations. The third and fourth entries here are cyclic reindexings of their source triples. Consecutive pairs share the first, second and third wire respectively, with signs $-,+,-$. Each rotation uses a fresh set of four terms. Thus there are
$$
 e=3\big(D(D-1)-1\big)
$$
disjoint paths. The exceptional directed pair has only two source triples and their rotations. Leave them alone.

The middle pair represents a two-column contraction with fixed middle factor. The ordered choices of a basis in the two-dimensional auxiliary space form a $\mathrm{GL}_2$ torsor. Changing the first pair of columns by a shear and the last by its inverse transpose gives
$$
 (C,\pi,X)+(Z,\pi,-A)
 =(C,\pi,X-A)+(Z-C,\pi,-A).
$$
The two extra copies of $C\otimes\pi\otimes A$ cancel. Now $X-A=E_{ji}+u_i$ and $Z-C=B_{ji}+u_j$. This preserves all three shared wires. For both directions together the [previous circuit](transported_maps.py) paid seven additions per slot for the two pairs of forms, including one shared difference. The new one pays four. At $\{0,1\}$ the change is from four to two. Across three maps this saves $9\binom D2-3$ additions. The [symbolic check](path_shear.py) tests each factor change, every shared wire including its sign, all gate counts and the exception. The repeated wires already existed before the shear.

## Use a common origin at the boundary

Keep $R'$ through the boundary calculation, eliminating $2D$ restorations in each forward slot. One example of the cancellation is
$$
  R_3(i)+L_3(D)-2(Y_3(i,D)+g)
  =R'_3(i)+L_3(D)-2Y_3(i,D).
$$
With $(a,b',c,f)=Y(i,D)$ and $(a',b'',c',f')=Y(D,i)$ the two differences $b''-f-g$ and $c'-f-g$ share origin $f+g$. The differences $b'-a'-g$ and $a'+g-c$ share $a'+g$. The sums $b''+c-g$ and $c'+b'-g$ can be formed directly. Reuse $2g$ from the margins and $u_i$ from the ordinary edges. The two closing rows retain their unshifted values.

The [boundary circuit and verifier](boundary_origin.py) give all $26D$ factors in each slot. The verifier substitutes independent formal edge entries, corner entries and margins in the source formulas, compares every coefficient and checks the transpose of the third map. The corner constants cost 11 additions and seven scales per slot. Each index adds 45 additions and seven scales per slot and another 26 scales in slot zero. The old boundary cost $198D+156D$ becomes $135D+33+47D+21$. Including the $6D$ row restorations, this saves $178D-54$. The test transpose adjustment stays at rank minus $b^2$ because the full test still has the same number of terms and sees every input coordinate.

At order 32 the two reductions are 1,077 and 2,794. Both sides now pay **105,311** linear operations in place of 109,182 and retain 14,180 products. This separates the new map costs from the effect of the 717 paths.

## The cost of one path

At side $u$, let a child circuit have $L,M$ operations in the two encoders, $R$ real scalar products and $Z$ operations in the linear decoder. Write $P=L+M+R+Z$ and $w=1$ for real data or $2$ for complex data. Choose identical child circuits on all four terms of this path. Use the free sign convention on its three edges.

* The repeated left input needs its encoder once. The repeated right input also needs its encoder once. This saves $L+M$.
* For products feeding one test wire, linearity gives $D(p)\pm D(q)=D(p\pm q)$ for the decoder $D$. Forming $p\pm q$ first costs $R$ real additions and saves one $Z$.
* The parent test transpose now receives one value in place of two on that wire. The omitted merge saves $wu^2$ additions. If more terms use that wire, add this pair first. All selected pairs are disjoint in each slot.

The net saving is $P-2R+wu^2$. Four independent charges $4P$ are replaced by
$$
 \boxed{3P+2R-wu^2}
$$
when the full parent maps are still charged separately. All $4R$ products remain. A padded child may crop inside its decoder, which is still linear. The last rebate uses the actual parent side $u$. The four-term identity requires agreement of the four child circuits on a path, even if other terms choose different schemes.

**Worked example at real order 4,096.** Both minima use base 32 with four transported binary factors, followed by classical order 8. Each base term has $u=128$, $P=2401\cdot960+4(2401-256)\cdot64=2,854,080$ and $R=2401\cdot512=1,229,312$. The saving is $717\cdot411,840=295,289,280$. The total goes from 42,246,601,472 to 41,951,312,192 with exactly 17,431,644,160 real products on each side. The earlier grid circuit costs 40,000,939,968 and remains cheaper here.


## Optimizing a child when a product can cost more than one

For a bilinear circuit of total price $C$ with $R$ real variable products, define the optimum
$$
 T_k(n)=\min\left[3^k C+2(4^k-3^k)R\right].
$$
At the root we want $T_0$. Suppose the current weights are $\alpha=3^k$ and $\beta=2(4^k-3^k)$. On a shared path the child contributes
$$
 \alpha(3P+2R)+4\beta R=3^{k+1}P+2(4^{k+1}-3^{k+1})R,
$$
before the parent rebate. This proves that a path calls $T_{k+1}$. An independent child still calls $T_k$. Charging only the cheapest child in isolation can miss the optimum.

For example, at side 10 a real classical product costs 1,900 with 1,000 variable products. A binary split with classical side 5 costs 1,950 with 875 products. Their weighted prices at $k=1$ are 7,700 and 7,600. In the unpeeled real plan at order 5,377 the winner uses base 34 and four transported factors. It chooses the first child for isolated terms and the second on paths.

For one square step let $b$ be the base size, $r_0$ its rank, $j$ the number of [transported binary factors](transported.md#give-both-sides-the-order-two-changes), and $a_0$ the shortened standalone linear charge. Put
$$
 d=2^jb,\quad q=7^j,\quad h=4^j,\quad r=r_0q,\quad
 v=\lceil n/d\rceil,\quad u=2^jv,\quad
 a=h a_0+4r_0(q-h)+3jb^2h/4.
$$
The last term pays the external basis changes once, before entering the base. Inside each base term the remaining binary factors cost $4w(q-h)v^2$ linear operations plus $q$ child circuits at side $v$. For the pure binary steps take $b=r_0=1$ and $a_0=0$. Outside LITA use $e=0$.

The independent option costs $rT_k(v)+\alpha wa v^2$. The shared option costs
$$
 q\big[(r_0-4e)T_k(v)+eT_{k+1}(v)\big]
 +\alpha w\big[a-e(4(q-h)+h)\big]v^2.
$$
Here $4(q-h)$ accounts for one fewer set of binary linear maps per path. The $h$ is the test-wire rebate. The difference per path is constant, so an intermediate number of paths cannot beat both endpoints. Each step admits all of its available paths or none. A path step reduces side by at least a factor of ten before rounding up. Hence a table through $N$ needs its next level only through $\lceil N/10\rceil$. Recursion stops at side one.

The other options retain their own product counts. Use $x=\lceil n/3\rceil$, $y=\lceil n/2\rceil$, $l=\lceil n/6\rceil$.

* Classical real or Cartesian stopping costs $\alpha w(2wn-1)n^2+\beta w^2 n^3$.
* Hopcroft–Kerr costs $15(T_k(x)+4T_k(l))+\alpha w(34xy+36x^2)$ for $n>1$.
* Complex recursion can take $3T_k^{\rm real}(n)+\alpha c n^2$ with $c=5$ for Cartesian or $4$ for [encoded coordinates](eisenstein.md). The encoded table omits classical Cartesian stopping. Take the lesser of the Cartesian price and the encoded price plus $9n^2$ at the external interface.

Let $F$ be the independent core minimum and $P$ the path core minimum at $k=0$, before a possible outer border. For each allow $s=n$ or any $7n/8\le s<n$ with one common tile side $1\le b\le n$ for the three remaining boxes of shapes $(n,n-s,n),(n-s,s,n),(s,s,n-s)$. Tile each axis upwards, charging the full core price of every tile, $wb^2$ per tile merge along the contracted dimension and $wn^2$ to join the border. The minima are $H,J$. The border does not recurse on further borders.

## Why the improvement persists

This is a computer-assisted proof with integer comparisons. The [price code](path_prices.py) stores the minimizing choices. The [bound checker](path_bounds.py) also expands those choices in terms of the unweighted operations and variable products at every stored order and depth, including all three coordinate systems.

### Paths alone above the checked range

Write $N=98,304$, $M=7,425$ and $\delta=9/1000$. In each internal coordinate system we prove
$$
 F(n)-P(n)\ge\delta\big(F(n)+53wn^2\big)\qquad(n\ge M).
$$
From $M$ through $N$ the minimum ratios on the left divided by the parenthesis, rounded down to parts per million, are 12,139 real, 11,134 Cartesian and 9,829 encoded. For $n>N$, follow the winning independent branch.

1. For a square with $v\ge M$, use the shared circuit inside each term independently at this level. By induction the saving is at least $\delta r(F(v)+53wv^2)$. The inequality $a\le53(r-d^2)$ holds on all 179 steps and $n\le dv$.
2. For $v<M$ test each step and each $\lfloor N/d\rfloor<v<M$ directly. Keep its fixed reference bill $B=rF(v)+wa v^2$. At the padded order $dv$ the checker exhibits a circuit costing at most $B-\delta(B+53w(dv)^2)$. It tries that step with and without sharing and, if needed, a different independent square step over already checked path children. The same circuit covers the entire interval $d(v-1)<n\le dv$. This checks 945,111 step and child-size pairs per coordinate system. It makes no assumption that the winner at $dv$ is unchanged.
3. In the rectangular branch both children are at least $M$. Its excess area $15(x^2+4l^2)-n^2$ is at least $21x^2$ and its maps cost at most $104wx^2$. For conversion, first prove the real result at this side and use $3\cdot53\ge2\cdot53+5$.
4. Classical stopping cannot win. A single binary split with $m=\lceil n/2\rceil\le0.501n$ and classical children costs $w(14wm+8)m^2<w(2wn-1)n^2$ here.

At the external complex interface the $106n^2$ allowance covers the $9n^2$ conversion. We thus have a saving of at least $\delta F(s)$ for an external core of either field.

For $s\ge84$ and $s\le n$ with $7n\le8s+7$, $F(n)\le(9/5)F(s)$. The checker verifies the upper endpoint through $N$ by monotonicity of the tables. For $n>N$ we only need the case $n>s$, hence $s\ge7N/8$. Follow the minimizing step for $s$ at order $n$. Simultaneous ceiling division by a common width preserves the relation, and even the largest width 1,024 leaves the smaller child at least 84. Indeed, $7n\le8s+7$ implies $n\le d(\lfloor 8\lceil s/d\rceil/7\rfloor+1)$ for integer $d\ge1$. The ratio of corresponding sides is at most $8/7+1/84$. This bounds every quadratic map ratio by its square and the classical bill ratio by its cube times $168/167$, all below $9/5$. Induction handles all child prices, with real prices first for complex conversion. The exterior charge also satisfies the growth bound.

Keep the optimal reference border at $n>N$. The candidate can use cheaper tiles or keep the same ones. Its core saving is at least $\delta F(s)\ge(5/9)\delta F(n)\ge0.005H(n)$. This establishes the half-percent guarantee at **every** larger order without any grid.

### From individual integers to all grid sizes

For $n\le N$ the checker considers every integer $n$. It first takes the smallest core difference over all allowed sides $s$. If that saving meets the requested fraction of $F(n)$, retaining the same border suffices. Otherwise use the [interval lower bound for the three border boxes](batch-only.md#all-intermediate-integers-below-65536). For any remaining order minimize both tiled costs exactly. The path comparison used 82 real and 98 complex exact fallbacks. This proves the path rows and even 1% through $N$ from 7,429 real and 5,154 complex.

For $n\le8,192$ we also use the [cycle and grid search](cycle_prices.py) with path-enabled core prices at its points. It retains the earlier full outer map charges for the extra grid options, which are feasible even with the new maps available. Apply the same border test, with 11 real and 36 complex exact fallbacks. This covers the intervals down to 5,959 and 3,688 for 1%, with overlap to the path proof above. No interpolation between sample orders enters the argument.

For $n\ge N$ the [tail verifier](path_tail.py) reprices 154 real and 157 complex [grid intervals](batch-only.tsv) and checks their coverage. The [power proof](batch-only.md#bound-on-unbatched-recursion-at-every-larger-order) applies with $\omega=\log_{32}14180$ and new constants $\lambda_1=4.48$, $\lambda_2=6.55$. In detail,

* The finite inequality $[100(F(n)+8wn^2)]^{120}\ge(100w\lambda_w)^{120} n^{331}$ holds through $N$ in each coordinate system. For the square induction put $m=\lfloor N/d\rfloor+1$. In the coefficient check use $\lfloor m^{3/4}\rfloor\le v^{\omega-2}$ in place of a common lower bound across widths. This matters at 34 and 36. The exceptional width-32 step of rank 14,180 satisfies $8(r-d^2)\le105311\le9(r-d^2)$.
* The rectangular, classical and complex conversion inequalities are checked with these new constants. The decreasing cost per unit volume from side 16 and the small-size floor give $H(n)\ge w(\lambda_w n^\omega-8n^2)$ from $N$.
* For each interval $[a,b]$, a grid of side $s\ge b$ with recomputed price $C_s$ satisfies $C_s+9ws^2\le(1-\epsilon)w\lambda_w a^{913/331}$ at the listed saving $\epsilon$. All comparisons use powers of integers and $913/331<\omega<331/120$. The last band spans a factor of 32. Scaling its circuits by successive order-32 layers costs at most $14180^j(C_s+9ws^2)-9w(32^js)^2$, so it covers every remaining integer including sizes between adjacent multiples of 32.

For powers of two the [sample file](path-samples.tsv) checks 2,048 through 65,536 using the explicit path and grid offers. The next power is 131,072, where the 6% and 8% guarantees already apply.


## When both sides can use grids

This comparison isolates path sharing. The [subsequent grid calculation](grid-reuse.md) retains the same reference and also reuses sums across addresses, resolving the ties at 2,048, 4,096 and 8,192.

For a stricter comparison the [control](path_grid_control.py) gives the independent and shared recursions **identical access to the same grid search** through 8,192. This includes the same catalog of digit choices, the same outer map prices and the same border optimization. The only change is whether the individual child circuits can share maps along paths. This control uses the core search in `cycle_prices.sweep` and `recurse`. The separate six-panel border and specialized cycle border searches are excluded on both sides.

The [128 comparisons](path-grid-control.tsv) include every multiple of 128 from 128 through 8,192 in each field. There are **18 wins and 46 ties for real inputs** and **23 wins and 41 ties for complex inputs**. Sharing wins at 1,664, 1,920, 2,176, 2,432, 2,816, 2,944 and 3,328 in both fields. At 2,048, 4,096 and 8,192 the two menus tie in both fields. The 1% theorem above uses the independent reference without grids.

| Input and order | Grids with independent children | Grids with paths available | Saved |
|---|---:|---:|---:|
| Real 1,280 | 1,662,147,500 | 1,647,144,275 | 0.902641% |
| Real 3,328 | 23,813,258,240 | 23,708,961,344 | 0.437978% |
| Real 4,096 | 40,000,939,968 | 40,000,939,968 | 0% |
| Complex 1,536 | 8,106,481,791 | 8,065,246,788 | 0.508667% |
| Complex 3,328 | 70,782,821,376 | 70,446,005,952 | 0.475843% |
| Complex 4,096 | 119,028,225,856 | 119,028,225,856 | 0% |
| Complex 5,888 | 343,156,841,531 | 337,662,520,469 | 1.601111% |

The control also prices consecutive integers beginning at the respective thresholds 496 and 148. The first real tie in this check is 1,547 at 2,865,538,992. The first complex tie is 1,545 at 8,477,762,281. Hence the improvement with equal grid access is strict throughout 496–1,546 real and 148–1,544 complex. The sample ties rule out extending those uninterrupted ranges with this menu.

## What the checks reproduce

The [106 sample records](path-samples.tsv) give the earlier reference, the shortened reference, the path circuit, both real-product counts, the path core and border tile, and the prices of available grid circuits. Blank cells mean that the indicated grid search was outside its recorded range or did not have a sample there. The last price takes the least available charge. The path and grid percentages use the shortened independent reference throughout. The earlier grid offers come from [cycle-samples.tsv](cycle-samples.tsv), with their reference columns checked against a fresh evaluation. The quoted wins are relative to the stated menu. An unexamined circuit could do better.

Run in this directory with Python 3.11 or later. Only the standard library is needed. The first two checks work offline. The two commands using `--source` require a local copy of the [pinned generator](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/scripts/lita.py), whose SHA-256 is checked before use.

~~~sh
python3 -B -S path_shear.py
python3 -B -S path_bounds.py
python3 -B -S boundary_origin.py --source /path/to/lita.py
python3 -B -S path_product.py --source /path/to/lita.py
python3 -B -S path_grid_control.py
~~~

[Dense verification](path_product.py) evaluates both new maps together on a base of size 10. The resulting products are compared entry by entry with integer matrix multiplication. All 57 paths, the three cyclic orientations, signed inputs and pre-decoder merges are exercised. It counts every executed scalar gate, including operations on padded zeros. These tests check correctness of the circuits at the stated sizes.

| Order | Child | Total operations | Parent test additions removed |
|---:|---|---:|---:|
| 20 | Binary, transported external basis | 37,997 | 228 |
| 20 | Binary, standard interface | 39,608 | 228 |
| 30 | Side 3 padded to 4, cropped before the parent | 153,903 | 513 |
| 40 | Binary, transported external basis | 190,852 | 912 |
