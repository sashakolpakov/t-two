# Packing a single square matrix product into twelve or fourteen terms

**For every integer order $n\ge6{,}629$ over the complex numbers and $n\ge9{,}807$ over the reals, the schedules below save at least 0.5% of real arithmetic against the minimum of the specified reference family.** These are sufficient bounds. At 4,096 the savings are 4.37% and 0.82%, but the tested schedules lose at 4,608.

The [twelve-row theorem](projected-grid.md) reduces the number of large sums the grid must form. This makes a difference at small block sizes. A second improvement is to choose which outer products share the grid. For instance, six terms from each of two real products can share a grid even when the third real product has a different recursion.

## Matched comparisons

This benchmark uses the original factored map prices P. The [updated comparison](weighted-cover.md#what-happens-to-the-earlier-batches) gives both sides the cheaper shared and reweighted maps T. Its real order 4,096 result changes sign. The consecutive-order proof on this page applies to P.

Each column counts all real operations for **one** matrix product. Both sides use the same arithmetic rules, the same recursive reference options and the same option to separate a narrow rim. Both can switch a complex square subproblem to three real products. A positive saving means fewer operations. The reference is minimized over its stated family. Each batched price is an attained circuit bound, with no optimality claim for the outer schedule.

| Order | Complex reference | Complex with batches | Saving | Real reference | Real with batches | Saving |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 2,889,751,552 | 3,395,451,392 | -17.50% | 1,000,190,976 | 1,301,539,456 | -30.13% |
| 2,048 | 19,563,332,608 | 19,851,238,058 | -1.47% | 6,668,872,704 | 7,234,582,472 | -8.48% |
| 2,744 | 44,685,769,388 | 44,122,938,788 | 1.26% | 15,136,844,388 | 15,992,496,208 | -5.65% |
| 3,072 | 60,185,113,600 | 58,938,492,018 | 2.07% | 20,422,261,760 | 21,023,816,240 | -2.95% |
| 3,430 | 83,515,164,696 | 80,079,089,972 | 4.11% | 28,294,718,472 | 28,869,051,376 | -2.03% |
| 4,096 | 134,283,615,232 | 128,419,575,520 | 4.37% | 45,352,252,416 | 44,979,735,556 | 0.82% |
| 4,608 | 185,728,188,416 | 189,602,977,730 | -2.09% | 62,672,191,488 | 64,880,148,708 | -3.52% |
| 6,144 | 414,805,765,120 | 375,756,174,304 | 9.41% | 139,710,817,280 | 130,977,694,152 | 6.25% |
| 6,629 | 515,773,031,294 | 512,052,607,171 | 0.72% | 173,407,304,493 | 177,120,940,600 | -2.14% |
| 8,192 | 929,346,454,528 | 841,131,274,696 | 9.49% | 312,146,340,864 | 281,015,462,784 | 9.97% |
| 9,807 | 1,553,689,442,904 | 1,450,835,231,385 | 6.62% | 521,017,255,305 | 513,967,485,800 | 1.35% |
| 10,000 | 1,657,851,312,896 | 1,495,760,938,629 | 9.78% | 556,105,855,488 | 514,133,873,000 | 7.55% |
| 12,288 | 2,875,038,576,640 | 2,463,182,275,456 | 14.33% | 964,995,660,800 | 846,083,885,248 | 12.32% |
| 16,384 | 6,280,393,535,096 | 5,469,392,113,664 | 12.91% | 2,163,746,681,856 | 1,877,200,402,432 | 13.24% |
| 16,500 | 6,467,064,284,428 | 6,146,548,682,412 | 4.96% | 2,261,199,163,376 | 2,097,549,733,656 | 7.24% |
| 20,000 | 10,881,421,576,376 | 9,509,658,766,400 | 12.61% | 3,813,746,751,728 | 3,141,040,592,200 | 17.64% |

For example at 10,000 the reference chooses a core of side 9,984 and tiles of side 16 on both input types. At 2,744 the complex reference uses a 2,736 core with tiles of side eight. Ignoring its freedom to use those splits would overstate both gains.

## The reference

Use the [square recurrence and cost conventions](arithmetic-cover.md#the-common-reference). Let $w=1$ for real inputs and $w=2$ for complex inputs. A real multiplication, addition, subtraction or nontrivial constant scaling costs one. A signed wire or a copy is free. Direct complex products cost six. A fused multiply-add counts as two real operations. Every circuit pays for its padded blocks, inputs, outputs and reconstructions. Indexing, memory transfers and floating-point accuracy are outside this model.

The square options are classical multiplication at any size, Strassen–Winograd, six other small bilinear bases and all 28 even [LITA bases from 10 through 64](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/scripts/lita.py). Their identities are assumed and their map counts are [checked separately](practical_bases.py). In the conversion-enabled model $3F_{\mathbb R}(n)+5n^2$ is an option at every complex square node. Here $F$ denotes the reference with the following additional branch.

For **both** sides, at every $n>1$ allow the [Hopcroft–Kerr 15-product decomposition](https://fmm.univ-lille.fr/2x3x3.html) rotated to format $(3,2,3)$. Let
$$
x=\lceil n/3\rceil,\quad y=\lceil n/2\rceil,\quad h=\lceil x/2\rceil.
$$
Each term multiplies an $x$ by $y$ matrix by a $y$ by $x$ matrix. The outer input forms require 17 additions each and the output needs 21, as verified on the [explicit coefficients](packed_products.py). Put
$$
E=w(34xy+21x^2),\qquad D=F(x)+4F(h)+wx^2.
$$
The extra option costs $E+15D$. Indeed, split the inner dimension after $x$. The main term is square of order $x$. The rest has inner size $y-x\le h$, so padding and splitting both outer dimensions at $h$ gives four squares. The last merge adds $x^2$ entries. The extra reference branch matters. At real order 53 it reduces the unpeeled reference from 279,450 to 273,618.

At the top level both methods may apply the [same optional remainder split](rim-cover.md#the-common-option) once, choosing any integer core side at least $7n/8$ and any common tile side from 1 through $n$. The reference $G(n)$ minimizes over *all* those choices with the new $F$ used for every core and tile. This comparison includes no claim about general rectangular algorithms, other simultaneous multiplication algorithms, or GPU libraries.

## What changes in the candidate

Write $R,L,M,Z$ for the [retained product count and three map charges](projected-grid.md#project-the-occupied-points-before-forming-sums) of a batch of $p=12$ or $14$ at digit length $t$. For square products of order $v$ put $k=\lceil v/t^3\rceil$. One grid costs
$$
J(v)=R F(k)+w(L+M+Z)k^2.
$$
All $p$ inputs are padded to side $kt^3$ and the outputs are cropped to $v$. The ordinary terms outside the grid can use the smaller side $v$.

**Pair two real products.** For $(A+iB)(C+iD)$ form $AC$, $BD$, $(A+B)(C+D)$ and recombine. Split just the first two by Strassen–Winograd at $u=\lceil n/2\rceil$. Take $p/2$ of the seven terms from each into one real batch. The cost is
$$
J_{\mathbb R}(u)+(14-p)F_{\mathbb R}(u)+30u^2+F_{\mathbb R}(n)+5n^2.
$$
The two Winograd transforms cost $15u^2$ each, and the five real matrices charged in the last term are two input sums and three output differences. The unbatched equivalent is already permitted by the three-real-product and Winograd choices in $F$.

**Pack a rectangular product.** Apply the same Hopcroft–Kerr outer decomposition as the reference. With $i=\lceil x/t^3\rceil$ and $j=\lceil y/t^3\rceil$, each retained point now multiplies blocks of format $(i,j,i)$. Direct classical evaluation costs $P=w(2wj-1)i^2$ per point. For conversion-enabled complex products take the smaller of this and $3(2j-1)i^2+2ij+3i^2$. Put $p$ of the 15 terms in one batch and price the other terms separately. This gives
$$
E+(15-p)D+RP+w\big((L+M)ij+Zi^2\big).
$$

**Use a square outer base.** For a base of order $d$ with $r$ products and $a$ additions and scalings combined, let $v=\lceil n/d\rceil$ and $r=pg+u$, $0\le u<p$. Use
$$
wav^2+gJ(v)+\min\{uF(v),J(v)\}.
$$
The last option fills unused places with zeros. The finite search uses $d=3,\ldots,8$, $4\le t\le13$ and both batch sizes. It also retains the [previous feasible square schedules](arithmetic-cover.md#charging-the-extra-operation). The proof needs just one affordable circuit at each order.

## Isolating the effect of the grid

Hold the outer formula and $t$ fixed in each row. Price the terms independently, then with a projected 14-row or 12-row grid. The final column gives the optimized reference, which can choose a different outer decomposition. All values are real operations.

| Order and input | Outer choice | $t$ | Independent | 14 rows | 12 rows | Optimized reference |
|---|---|---:|---:|---:|---:|---:|
| 2,048 complex | Two Winograd products | 7 | 20,723,975,168 | 20,635,097,762 | 19,851,238,058 | 19,563,332,608 |
| 2,048 real | Hopcroft–Kerr | 7 | 8,206,234,772 | 7,786,798,150 | 7,234,582,472 | 6,668,872,704 |
| 3,072 complex | Two Winograd products | 8 | 63,007,257,600 | 61,161,375,632 | 58,938,492,018 | 60,185,113,600 |
| 3,072 real | Hopcroft–Kerr | 8 | 24,050,890,752 | 22,722,382,732 | 21,023,816,240 | 20,422,261,760 |
| 4,096 complex | Two Winograd products | 8 | 138,926,185,472 | 129,889,982,464 | 128,419,575,520 | 134,283,615,232 |
| 4,096 real | Hopcroft–Kerr | 7 | 53,287,666,148 | 44,979,735,556 | 45,399,262,820 | 45,352,252,416 |
| 6,144 complex | Hopcroft–Kerr | 8 | 467,564,891,136 | 375,756,174,304 | 397,824,662,112 | 414,805,765,120 |
| 6,144 real | Lille order four | 8 | 147,252,756,480 | 141,715,110,576 | 130,977,694,152 | 139,710,817,280 |
| 8,192 complex | Hopcroft–Kerr | 7 | 1,037,477,883,980 | 841,131,274,696 | 922,445,366,180 | 929,346,454,528 |
| 8,192 real | Lille order four | 8 | 323,041,902,592 | 295,933,293,568 | 281,015,462,784 | 312,146,340,864 |

At complex order 3,072, packing all fourteen terms still loses to the optimized reference. Using twelve instead saves 2,222,883,614 operations relative to that fourteen-term schedule, even after paying for two singles. At real order 4,096 the fourteen-row construction wins. Its grid uses $(i,j,i)=(4,6,4)$ blocks. The grid costs 41,301,875,584 operations, the last rectangle 3,543,557,584 and the outer forms 134,302,388. If the reference alone gets all constant scalings for free, its unpeeled real cost there is 44,698,694,656, which is cheaper than this candidate. The real gain at that order depends on charging those scalings.

## Proof for consecutive orders

The [verifier](packing_cover.py) uses exact integers in all proof comparisons. Floating-point percentages appear only in its reports.

1. **Lower bound for the enlarged recursion.** The [square proof](arithmetic-cover.md#proof-for-every-order) gives $F(n)\ge w(\lambda n^\omega-10.5n^2)$, with $\omega=\log_{32}14180$ and $\lambda$ equal to $19/4,7,81/10$ for real, conversion-enabled complex and direct complex respectively. The program repeats the induction base through 40,000 with the enlarged recurrence and the fixed scales free. For $n>40{,}000$ it remains to handle Hopcroft–Kerr. Since $\omega<331/120$, integer powering gives $3^\omega<21$ and $6^\omega<141$. Thus
$$
15(x^\omega+4h^\omega)\ge15(1/21+4/141)n^\omega>1.1n^\omega.
$$
Also $x\le0.36n$ and $h\le0.18n$, so $15\cdot10.5(x^2+4h^2)<42n^2$. The extra $0.1\lambda n^\omega$ exceeds $42n^2$ since $\lambda\ge4$ and $n^{\omega-2}>n^{3/4}>1000$. This proves the new induction step, even discarding the positive map costs. The conversion option uses the enlarged real recursion, including inside the finite checks.

2. **Through 19,999.** The added reference branch is nondecreasing by the same ceiling induction. The [monotone lower bound $B$ for the optimal split](rim-cover.md#finite-certificate-through-19999) therefore applies using the new $F$. On an interval $[a,b]$ the verifier supplies either a single padded circuit or a core smaller than $a$ with a fixed tile side feasible throughout the interval. For the latter, overcharge the rim by one tile addition per tile product. This bound is nondecreasing in the requested order. The verifier reconstructs the circuit cost $T$ for the upper endpoint or a larger padded size, then requires $200T\le199B(a)$. There are 47 intervals from 6,629 for complex with conversion, 22 from 9,807 for real, and 30 from 7,500 for direct complex.

3. **Every larger order.** With the enlarged reference, the verifier repeats all the [finite bands and the unbounded LITA-32 extension](arithmetic-cover.md#proof-for-every-order). This gives at least 1% on every unpeeled core of side $s\ge17{,}500$ in all three models. The [upper bound on reference cost](rim-cover.md#extension-from-20000) is checked again on 349 intervals per model. For $n\ge20{,}000$ an optimal split has $s\ge7n/8$, and
$$
\frac{F(s)}{G(n)}\ge \frac{F(s)}{F(n)}
\ge\frac{0.99}{1.25}(7/8)^3>\tfrac12.
$$
Keeping the remainder identical and changing the core alone saves at least 0.5% of the whole. An unsplit optimum already has the full saving. The same proof transfers at least 4% from 69,000 onward in the real and conversion-enabled complex comparisons.

## Checks

~~~sh
python3 -B projected_grid.py
python3 -B packed_products.py
python3 -B packing_cover.py --print-intervals --controls 1024 2048 2744 3072 3430 4096 4608 6144 6629 8192 9807 10000 12288 16384 16500 20000
~~~

Run in this directory with NumPy. The outer checks test all 64 Winograd and 324 Hopcroft–Kerr tensor coefficients. The 18 packed fixtures use small exact integer and Gaussian integer matrices, both batch sizes, and padding across several boundaries. They use direct multiplication for unbatched terms to isolate the identities. The separate optional command `python3 -B batch_composition.py` downloads the pinned Lille inputs and also compares four batches of twelve against three batches of fourteen plus six singles on the same order-96 core.

The proofs concern exact arithmetic. Timing, numerical stability and practical memory consumption of these new schedules remain unmeasured.
