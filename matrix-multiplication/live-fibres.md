# Which tensor fibres reach a product?

**A strict arithmetic saving persists at every real square order from 259 and every complex square order from 165.** This comparison gives both sides the three-point coordinates for complex data, including all conversion costs. The reference already shares proportional sums in the order-four maps. For each order both sides independently optimize the same choices of recursion, grouping, point arithmetic and remainder.

| Inputs | Guaranteed from | Guaranteed through 65,536 | Guarantee with no upper cutoff | Preceding order |
|---|---:|---:|---:|---:|
| Real | 259 | 0.00512% | 0.00001% | Tie at 258 |
| Complex | 165 | 0.00255% | 0.00001% | Tie at 164 |

The last guarantee is one operation per ten million. It establishes persistence. The stronger finite bounds use every integer side, including the gaps between convenient block sizes. The two previous complex ties at 21,504 and 59,319 are resolved by the new pruning alone.

One real addition, subtraction, multiplication or fixed nonunit scaling costs one. Signs and copies are free. The count includes padding, mergers, transposition and conversion of two Cartesian inputs and one output. These are bounds on the costs of specified exact circuits. They imply no minimum tensor rank, numerical stability, memory-traffic bound or measured throughput gain.

## The comparison

Use the [179 square steps and common recursion](transported.md#the-two-optimizations). Both sides get the same transported order-two changes, all five square grids, 12- and 14-row rectangular and paired batches where applicable, recursive rectangular point prices and one optional rim. Arbitrary integer digit lengths $t\ge4$ are allowed. An outer grid can use the entire unbatched recursion at each square point. Only the outer stage batches independent products. A core or unbatched tile can use [three-point coordinates](eisenstein.md#a-three-point-tensor-with-four-additions) for a total extra $9s^2$ operations at its own side $s$.

* **Reference** uses T, the [shared 344-operation order-four circuit](four-maps.md#what-comes-from-the-torsor) and the original grid map charges.
* **Revised maps** keep those grid charges and use [shared signed margins and reversed edges](transported.md#what-changes-in-the-linear-maps) and the 328-operation order-four circuit with product-one rescaling.
* **Pruned** keeps the revised maps. It also skips the unused fibre sums described here and groups equal centered correction weights. The point count and the bilinear tensor of each individual grid stay fixed.

The theorems compare the first and last versions. Intermediate prices isolate how much the last change buys. In particular, the pruning does nothing for an order whose best circuit never chooses a grid and whose alternatives remain more expensive.

**Where LITA enters.** The reference includes all 28 [pinned LITA bases](weighted-cover.md) of even order from 10 to 64. Let $P,S,T$ denote the earlier 35-base prices with one optional rim. For each of their square steps, [the verifier](live_cover.py) checks that the reference has a step of identical width and rank at equal or lower linear cost. It also admits the same classical, rectangular and three-real-product branches and every earlier rim. Induction on the recursion therefore gives
$$
 \text{Pruned}(n)\le \text{Reference}(n)\le T(n)\le S(n)\le P(n).
$$
In particular the [earlier bound against P](weighted-cover.md#an-optional-rim-on-both-sides) of at least 0.6% from 228 real or 165 complex still holds. It measures the combined changes since P. The smaller percentages above compare against a stronger reference that already benefits from T and can use the grids. None of these comparisons establishes a reduction in the number of bilinear products at a fixed base.

## A sum can die before the tree starts

A row partitions nine labels into omission sets $O_0,O_1,O_2$ of size three. Slot $s$ encodes a six-dimensional array on the labels outside $O_s$. Each of the three slots then adds the encoded arrays over all rows. Pointwise multiplication contracts the first two sums against the third. Use the [two-exclusion construction](projected-grid.md#the-construction) for 12 or 14 rows and the [three-zero sections](weighted-sections.md#one-change-of-section) for 23 or 24. A label's excluded point for a slot is fixed across all rows. This common choice lets us test a leaf against the other two slots before forming any of the three sums.

On each label, a point is ordinary if it excludes no slot. There are $t-1$ ordinary values. Write $D_s$ for the labels where slot $s$ is excluded. A row in slot $s$ can contribute precisely when $D_s\subseteq O_s$. A grid point is retained if at least one row can contribute in each slot. The earlier [projected sums](section-total.md#what-one-weighted-grid-costs) already omitted unused tree nodes. Here the test goes back through the individual one-label maps that supply the leaves.

For instance, take a weighted leaf, and consider its last axis. Its sum point excludes the other active slot $a$. Set three more active coordinates to values excluding $a$ as well. The leaf can be nonzero, but **no** row in slot $a$ can contain all four exclusions in its three omissions. The sum feeds no product. The remaining two values can even be ordinary. This argument uses the common exclusion convention across the product of torsors and is independent of the numerical input.

### Exact reverse dependencies

Fix one leaf and slot $s$. Let $a,b$ be the other slots. Each of the six active labels has the following alternatives.

* An ordinary digit can take $t-1$ values.
* One exceptional digit excludes the omitted slot on that label.
* A sum point excludes the other active slot. It reads all $t$ digits along its axis.

The last alternative occurs on all six weighted axes. In the two-exclusion construction it occurs only on the three axes centered in slot $s$. The other three axes are insertions with signs or copies. A zero output of the current slot is irrelevant.

Encode a projected address by disjoint masks $X,Y$ of sum points and exceptional digits. All remaining active labels are ordinary. The address has multiplicity $(t-1)^{6-|X\cup Y|}$. The leaf's own three omissions can be filled with ordinary values, since removing exceptional labels can only make the other slots easier to satisfy. The final address is therefore needed exactly when
$$
 (X\cap O_b)\cup(Y\cap O_a)\subseteq O_a^{(i)},\qquad
 (X\cap O_a)\cup(Y\cap O_b)\subseteq O_b^{(j)}
$$
for some rows $i,j$, possibly different. The superscripts refer to the other slots' full row lists.

Let $N(S)$ be the set of needed signatures when precisely the axes in $S$ have been transformed. Starting with the final set just obtained, undo an axis $j\in S$. A signature without a sum there stays unchanged. A signature with $j\in X$ is replaced by
$$
 (X\setminus\{j\},Y),\qquad (X\setminus\{j\},Y\cup\{j\}).
$$
The first accounts for all ordinary input digits and the second for the exceptional digit. Take the union, deduplicating identical signatures. These operations commute on distinct axes since the inverse dependency of a tensor product is the product of the one-axis dependency relations. Every ordinary digit in a class has the same reachability. Thus $N(S)$ depends only on $S$.

The number of required fibre sums when $j$ is applied last within $S$ is
$$
 h(S,j;t)=\sum_{(X,Y)\in N(S),\,j\in X}(t-1)^{6-|X\cup Y|}.
$$
Each requires $t-1$ additions. For an axis order use the sum along its chain of subsets. The [implementation](live_fibres.py) computes an order separately for each leaf at $t=8$ by the recurrence $D(S)=\min_{j\in S}(D(S\setminus\{j\})+h(S,j;8))$, with $D(\varnothing)=0$. It reuses this order at every $t\ge5$ and solves the same recurrence at four for the shorter weighted grids. There are at most 64 subsets per leaf.

On odd weighted grids we conservatively retain **all** original fibre scaling charges. Some scales apply to a digit that survives even when the sum is dead. Point weights and tree charges also remain. The unpruned scale allowance is independent of the axis order. Transposing the output-test map still costs at most the remaining forward additions plus $R-pt^6$, because its $pt^6$ inputs are needed and it has $R$ retained outputs. Apply the [transposition argument](projected-grid.md#project-the-occupied-points-before-forming-sums) after deleting unused gates.

### Which order minimizes the sum count?

For $t\ge5$, the orders obtained at eight minimize the number of required fibre sums for every leaf of each of the four grids, among the permutations of that leaf's one-axis operations. The [order checker](live_fibres_check.py) enumerates $3p\cdot3!$ permutations for each projected support and $3p\cdot6!$ for each weighted support, **101,988 permutations** altogether. For every alternative it subtracts the chosen sum polynomial. The coefficients are nonnegative after replacing $t-1$ by $(t-5)+4$. This proves the claim throughout the infinite range. It concerns the order of the given one-axis maps, leaving arbitrary alternative circuits open.

At $t=4$ use the exact minimum at four. It agrees with the same choices on 12 and 14 rows. On 23 and 24 rows it removes respectively 9 and 18 more sums in the middle slot, each saving three additions.

For reproduction, the entries below are the coefficients of the selected sum counts over all leaves of a slot in ascending powers of $t-1$, for $t\ge5$.

| Grid | Slot | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---:|---:|---:|---:|---:|---:|
| 12 | All | 0 | 116 | 398 | 460 | 216 | 36 |
| 14 | Left | 0 | 152 | 490 | 550 | 252 | 42 |
| 14 | Right, test | 0 | 154 | 494 | 552 | 252 | 42 |
| 23 | Left | 0 | 641 | 1,813 | 1,762 | 738 | 114 |
| 23 | Right | 0 | 682 | 1,956 | 1,877 | 771 | 116 |
| 23 | Test | 0 | 685 | 1,912 | 1,835 | 757 | 115 |
| 24 | Left, test | 0 | 739 | 2,020 | 1,925 | 791 | 120 |
| 24 | Right | 0 | 758 | 2,122 | 1,988 | 806 | 120 |

For a slot sum count $N$ the reduction in scalar additions is $(t-1)(pB-N)$, where $B=t^3((t+1)^3-t^3)$ in a projected grid and $B=(t+1)^6-t^6$ in a weighted grid. At $p=24,t=8$ the three slots together save 36,996,764 additions for scalar real points. At square point side $k$ the saving scales by $wk^2$, with $w=1$ real and $w=2$ complex. For rectangular points multiply separately by the corresponding input or output area.

The older [centered 24-row circuit](batch-linear.md#linear-cost-of-one-batch) uses a different identity. There, the output weight for a deletion $D$ is $(-(t+1))^{|D|}$. At the same output leaf, add contributions of equal positive deletion size before applying their common weight. The number of additions stays fixed and 62 scaled contributions form 36 distinct leaf and degree pairs. This saves $26(t+1)^6$ fixed scales, with the original sign convention left intact on both sides.

## Proof at every larger order

Here is why a gain in a finite table can persist even if another schedule takes over at large orders. The [integer verifier](live_cover.py) checks the inequalities below. All percentages are relative to the optimized reference bill.

### Square recursion before batching

For each of real, Cartesian complex and already encoded complex multiplication, write $f,g$ for the reference and revised unbatched prices before charging an exterior conversion. Let $w=1$ for real and $w=2$ otherwise. Use the [square and rectangular recurrences](transported.md#the-two-optimizations) with matching 179 square options. The prices include switching to three real products in Cartesian or encoded coordinates. In a square step $(d,r,a)$ the candidate has the same rank and a map price at most $a$, with $a\le53(r-d^2)$.

For all $v\ge257$, putting $v'=\lceil 8v/7\rceil$, we have
$$
 f(v)-g(v)\ge\frac{f(v)+53wv^2}{2000},\qquad f(v')\le2f(v). \tag{1}
$$
Check every integer through $1024\cdot256=262144$. Here are the smallest difference ratios rounded down and the largest growth factors rounded up, in millionths.

| Square table | Minimum difference ratio | Maximum growth |
|---|---:|---:|
| Real | 968 | 1,556,970 |
| Cartesian | 1,135 | 1,551,078 |
| Three-point | 847 | 1,555,340 |

For larger $v$, all child sides are at least 257. Follow the reference optimizer. Classical stopping loses to one Winograd split with classical leaves. For a square step of child side $m$, the inequality $53(rm^2-v^2)\ge am^2$ pays for the parent's allowance and its map cost. In the rectangular branch put $x=\lceil v/3\rceil$, $y=\lceil v/2\rceil$, $h=\lceil v/6\rceil$. Then $15(x^2+4h^2)-v^2\ge21x^2$ and $34xy+36x^2\le104x^2$. Since $53\cdot21\ge104$, the same induction applies. For three real products use the real result at $v$ and $3\cdot53\ge2\cdot53+5$, covering the four- and five-addition formulas.

Simultaneous ceiling division sends any enlarged child of original side $m$ to a side at most $\lceil8m/7\rceil$. Indeed $v\le dm$ implies $\lceil8v/7\rceil\le d\lceil8m/7\rceil$. Linear charges grow by at most $(8/7+1/257)^2<2$. Following the same branches proves the growth inequality.

### Start from the winning core

Fix a reference optimum for order $n$, with core $s$ in $[7n/8,n]$. A candidate can copy its rim because every unbatched tile has an equally cheap or cheaper version. For a relative guarantee, an upper bound on the whole reference bill can come from **any** feasible whole-order schedule, even a different one.

Take $s\ge769$, which holds for every $n\ge878$. In any of the following cases an encoded core pays its $9s^2$ on both sides. To bound an enlarged whole-order price include $9n^2$ whenever needed.

* **Unbatched.** By (1) the saving at $s$ covers at least $1/4000$ of $2f(s)+9n^2$, an upper bound on the bill.
* **Paired.** Two real products are batched after order-two splitting. The third still uses the unbatched real price $f_R(s)$. Its change alone gives the left side of (1) in the real table. At $n$ the Cartesian three-product route costs at most $6f_R(s)+5n^2$, so the fraction is at least $1/12000$.
* **Rectangular.** The batch packs 12 or 14 of the 15 terms. At least one ordinary term remains, containing $f(x)$ for $x=\lceil s/3\rceil\ge257$. At $n$ use a whole unbatched rectangular split. Its large child is at most $\lceil8x/7\rceil$, its small child at most $x$. This price is bounded by
$$
 15(2+4)f(x)+4\cdot104wx^2+9\cdot36x^2
 \ \le\ 90(f(x)+53wx^2).
$$
Here $n\le6x$. The saving on the single large child gives a fraction at least $1/180000$.
* **Square groups.** This remaining case is the one where the old comparison could tie. The next argument supplies at least $1/10^7$.

### Square groups, all point sides and digit lengths

Choose the reference group size $p$ and grid type. Write $R(t)$ for its point count and $A(t)$ for the sum of its three linear charges. Put $q=t^3$, $v=\lceil s/d\rceil$, $k=\lceil v/q\rceil$ and $j=\lceil8k/7\rceil$. One group costs
$$
 J(t,k)=R(t)f(k)+wA(t)k^2 .
$$
A square schedule has $b$ batches, possibly including a zero-filled final one, plus ordinary remaining products. With $b=0$ the unbatched argument applies. Otherwise $r\le2pb$. At $n$, use the same outer base and at most $b+1\le2b$ batches, filling any remainder with zeros. The enlarged child fits $jq$. Including the outer map and any coordinate conversion, the whole reference cost is at most $bH$, where
$$
 H=2J(t,j)+106pw(jq)^2.
$$
Indeed $wa+9d^2\le53wr$. It suffices to save $H/10^7$ on each of the $b$ original batches. We may leave any original single products as they are. When an alternative digit length is used, all original batches use it together. Optimizing the last incomplete group can only improve the resulting cost.

1. **Large point side $k\ge257$.** The polynomial check gives $8A(t)+424pt^6\le530R(t)$ for all five grids and all $t\ge4$. By (1) and $j\le2k$ we have $H\le10R(t)(f(k)+53wk^2)$. Changing the point products alone saves at least $H/20000$.
2. **Small point and $t\ge50$.** For each $1\le k\le256$ verify $J(t,k)\ge J(\lceil t/2\rceil,8k)$. The new grid can hold the same work. Its actual required point side can be even smaller. Among reference minimizers choose the least digit length, so this case is unnecessary. Both this test and the preceding one use only polynomials of degree at most nine on arithmetic progressions. Check all ten initial forward differences, on the two parities for the first test and the four classes modulo four for the second. The Newton expansion proves nonnegativity on each entire progression.
3. **Remaining pairs.** Check all $46\cdot256$ pairs per grid and field with $4\le t\le49$ and $1\le k\le256$. Start with the revised point table and pruned linear charge at the same $t,k$. If the saving is below $H/10^6$, also allow $4\le u\le50$ and point side $l=\lceil kt^3/u^3\rceil\le2304$ with that same grid type. The circuit has capacity at least $kt^3$. The smallest verified fractions of $H$ across the five grids, rounded down in billionths, are 159 real, 108 Cartesian and 110 encoded. Each exceeds the required 100.

This proves the bound independently of which core, field representation, grid, grouping or rim becomes optimal as $n$ increases.

## Stronger finite bounds and the small orders

The [practical verifier](live_prices.py) computes optimized whole-core prices $B(s),C(s)$ for the reference and the pruned candidate through $N=65536$. The [endpoint sweep](transported.md#reproduction) applies to the new grids as well. The verifier checks nondecreasing prices and the unbatched tile comparison. It covers all digit lengths since every point has side one from $t=41$ onward and the step-two differences of point and combined linear charges are nonnegative on each parity there.

For the reference optimizer's core $s$, the saving in the final bill is at least $B(s)-C(s)$ by copying its rim. The reference bill is at most $B(\min(N,\lfloor8s/7\rfloor))$ by using a whole-order circuit. Integer division gives the following minimum lower bounds, in units of $10^{-7}$.

| Inputs | Checked core sides | Minimum | First side attaining the rounded bound | Remaining whole orders | Minimum there |
|---|---:|---:|---:|---:|---:|
| Real | 257–65,536 | 512 | 52,501 | 259–292 | 55,086 |
| Complex | 161–65,536 | 255 | 30,577 | 165–182 | 54,724 |

The remaining whole orders use the exact two rim minima. These checks cover the entire range through 877 needed for the unbounded result. The verifier also compares the exact minima at every smaller positive order. The candidate costs no more at any of them. There are 212 real and 143 complex ties, the last at 258 real and 164 complex. At order one a strict universal saving against the real scalar product is impossible.

## Practical prices

Each cost column counts real operations for one product. “Total” compares pruning plus the revised maps against the reference. “Extra” compares the pruned price against the revised maps with the earlier grid encoders. The plans are optimized separately. The original encoders charged full axis extensions before projecting the addition trees. If the same pruning is already available to an implementation, its saving cannot be counted again.

### Real orders

| Order | Reference | Revised maps | Pruned | Total | Extra |
|---:|---:|---:|---:|---:|---:|
| 256 | 20,420,928 | 20,420,928 | 20,420,928 | 0.000000% | 0.000000% |
| 258 | 21,212,492 | 21,212,492 | 21,212,492 | 0.000000% | 0.000000% |
| 259 | 21,612,909 | 21,493,850 | 21,493,850 | 0.550870% | 0.000000% |
| 512 | 135,382,016 | 134,327,040 | 134,327,040 | 0.779259% | 0.000000% |
| 1,024 | 904,414,976 | 900,195,072 | 900,195,072 | 0.466589% | 0.000000% |
| 2,048 | 6,155,508,992 | 6,138,629,376 | 6,138,629,376 | 0.274220% | 0.000000% |
| 3,072 | 18,934,717,680 | 18,896,738,544 | 18,896,738,544 | 0.200579% | 0.000000% |
| 4,096 | 42,377,542,400 | 42,310,023,936 | 42,310,023,936 | 0.159326% | 0.000000% |
| 4,608 | 58,653,874,224 | 58,562,331,696 | 58,562,331,696 | 0.156072% | 0.000000% |
| 6,144 | 130,137,784,776 | 130,100,036,040 | 130,076,232,624 | 0.047298% | 0.018296% |
| 8,192 | 279,522,290,560 | 279,455,181,696 | 279,412,864,512 | 0.039148% | 0.015143% |
| 12,288 | 841,055,720,384 | 840,920,683,456 | 840,866,518,464 | 0.022496% | 0.006441% |
| 16,384 | 1,853,379,453,440 | 1,852,705,907,200 | 1,852,584,186,496 | 0.042909% | 0.006570% |
| 21,504 | 4,025,825,189,852 | 4,025,392,724,956 | 4,025,226,844,668 | 0.014863% | 0.004121% |
| 32,768 | 12,538,373,465,600 | 12,532,112,644,096 | 12,531,625,761,280 | 0.053816% | 0.003885% |
| 59,319 | 64,101,727,163,600 | 64,098,208,301,200 | 64,042,107,960,400 | 0.093007% | 0.087522% |
| 65,536 | 81,503,721,541,184 | 81,499,426,573,888 | 81,441,176,740,480 | 0.076739% | 0.071473% |

### Complex orders

| Order | Reference | Revised maps | Pruned | Total | Extra |
|---:|---:|---:|---:|---:|---:|
| 164 | 18,697,641 | 18,697,641 | 18,697,641 | 0.000000% | 0.000000% |
| 165 | 19,110,249 | 18,890,073 | 18,890,073 | 1.152136% | 0.000000% |
| 256 | 59,561,088 | 59,033,600 | 59,033,600 | 0.885625% | 0.000000% |
| 512 | 393,823,488 | 391,713,536 | 391,713,536 | 0.535761% | 0.000000% |
| 1,024 | 2,663,168,256 | 2,654,728,448 | 2,654,728,448 | 0.316909% | 0.000000% |
| 2,048 | 18,263,074,560 | 18,229,315,328 | 18,229,315,328 | 0.184850% | 0.000000% |
| 3,072 | 56,339,307,216 | 56,263,348,944 | 56,263,348,944 | 0.134823% | 0.000000% |
| 4,096 | 124,418,138,080 | 124,316,860,384 | 124,306,281,088 | 0.089904% | 0.008510% |
| 4,608 | 174,614,031,504 | 174,430,946,448 | 174,430,946,448 | 0.104851% | 0.000000% |
| 6,144 | 367,757,504,864 | 367,689,986,400 | 367,662,903,904 | 0.025724% | 0.007366% |
| 8,192 | 818,668,243,840 | 818,331,470,720 | 818,270,610,368 | 0.048571% | 0.007437% |
| 12,288 | 2,424,049,753,536 | 2,423,292,014,016 | 2,423,155,078,224 | 0.036908% | 0.005651% |
| 16,384 | 5,338,416,569,344 | 5,337,069,476,864 | 5,336,826,035,456 | 0.029794% | 0.004561% |
| 21,504 | 11,661,237,649,768 | 11,661,237,649,768 | 11,660,554,238,732 | 0.005861% | 0.005861% |
| 32,768 | 36,295,943,091,712 | 36,245,676,042,752 | 36,244,702,277,120 | 0.141175% | 0.002687% |
| 59,319 | 181,619,982,242,514 | 181,619,982,242,514 | 181,535,705,730,954 | 0.046403% | 0.046403% |
| 65,536 | 221,844,838,650,112 | 221,836,248,715,520 | 221,719,749,048,704 | 0.056386% | 0.052516% |

The two ties in the [earlier comparison](four-maps.md#complex) give direct checks that the last column measures an independent effect. In both cases all three optimizers select the same plan and use the three-point basis.

* At 21,504, the rank-153 base of order six uses eleven 14-row groups with $t=8$, including one zero-filled remainder. Their point side is seven. Removing 633,962 scalar additions across the three maps per grid saves $2\cdot11\cdot7^2\cdot633962=683{,}411{,}036$ real operations.
* At 59,319, the rank-23 base of order three uses one weighted 23-row group with $t=13$ and point side nine. The saving is $2\cdot9^2\cdot520225380=84{,}276{,}511{,}560$ real operations.

## Reproduction

Use standard-library Python 3.11 or later. Run separately from this directory. These checks are offline, use the repository's base prices, and allocate no large numerical matrices.

~~~sh
python3 -B -S live_fibres_check.py
python3 -B -S live_cover.py
python3 -B -S live_prices.py --report
~~~

The first check enumerates actual addresses and traces the nonzero one-axis dependencies for every leaf and slot at lengths two and three. It also checks all axis permutations and polynomial signs. The second checks the three unbatched inductions and the full square-grid argument. The third checks both practical ranges, including the smaller orders. With the report flag it reconstructs each winning core by direct enumeration and verifies the two isolated differences above. All proofs use integer comparisons. Only percentages in the sample tables are rounded for display.
