# How much does the torsor construction save at practical orders?

**The construction saves at least 3.75% of the total real arithmetic for real inputs and 3.09% for complex inputs on every power of two from 2,048.** The proof covers every positive multiple of 4,096 and separately covers 2,048. For example the real cost at 4,096 drops from 42,310,023,936 to 40,000,939,968. This uses the [eight block products on six torsors](cycle-eight.md).

Here are sufficient bounds against the same **unbatched** reference, with no upper cutoff. Percentages are fractions of the reference price.

| Orders | Real saving at least | Complex saving at least |
|---|---:|---:|
| Every multiple of 4,096 | 3.88% | 3.09% |
| Every power of two from 2,048 | 3.75% | 3.09% |
| Every multiple of 2,048 | 1% | 2.5% |
| Every multiple of 1,024 from 2,048 | 0.20% | 0.06% |
| Every multiple of 512 from 1,536, except the ties below | 0.17% | 0.06% |

At real order 33,280 and complex order 25,088 the finite menu ties the reference. At order 1,024 both fields tie. These equalities concern the tested menu. They leave open better circuits. At order one the real reference already uses a single multiplication, so a strict arithmetic saving at every positive order is impossible.

When the order need not be a multiple of anything the following guarantees hold.

| Guaranteed saving | Every real order from | Every complex order from |
|---|---:|---:|
| 0.10% | 44,168 | 26,661 |
| 1% | 50,431 | 38,102 |
| 2% | 98,304 | 38,645 |
| 3% | 98,304 | 50,191 |
| 4% | 98,304 | 50,439 |

## What the comparison measures

Use the [unbatched price and rim](batch-only.md#identical-arithmetic-and-recursion-choices) unchanged. Each side gets the same 179 square steps, including 28 pinned LITA bases, the 328-operation order-four maps, the rectangular split, classical stopping, three-real-product conversion and optional three-point coordinates. Both optimize the core and a common tile width for its rim. Charge one per real addition, subtraction, product or fixed nonunit scaling. Signs and copies are free. A fused multiply-add counts as two. Costs include padding, input and output maps, conversions and assembly for one exact square product.

Write $F(n)$ for the best unbatched core and $G(n)$ for the reference after allowing the rim. A candidate may use one torsor grid stage per path through the core. The tiles always use $F$. The [sample file](cycle-samples.tsv) reports three bills at each order.

* **Unbatched** is $G(n)$.
* **Without cycle** adds the projected and weighted grids, coordinated restrictions, transported changes and the option to place a grid below ordinary recursive steps.
* **With cycle** also permits [the six-label construction](cycle-eight.md), both directly and in rectangular products.

The total saving compares the first and third bills. The extra saving compares the second and third with the second as denominator. In particular the full saving cannot be attributed to the cycle alone.

| Order | Real total | Real extra | Complex total | Complex extra |
|---:|---:|---:|---:|---:|
| 1,024 | 0.000000% | 0.000000% | 0.000000% | 0.000000% |
| 1,536 | 0.172774% | 0.172774% | 0.568787% | 0.568787% |
| 2,048 | 3.755506% | 3.755506% | 4.107041% | 4.107041% |
| 3,072 | 5.291229% | 5.291229% | 5.547042% | 5.547042% |
| 4,096 | 5.457534% | 5.457534% | 5.661333% | 4.246008% |
| 6,144 | 5.930953% | 5.127202% | 5.563002% | 0.945181% |
| 8,192 | 7.143247% | 1.620925% | 3.099496% | 0.094346% |
| 10,000 | 7.577898% | 6.910462% | 4.139142% | 2.627332% |
| 14,848 | 3.213021% | 3.213021% | 0.113910% | 0.113910% |
| 16,384 | 4.178935% | 0.000000% | 4.369985% | 0.000000% |
| 19,456 | 0.204786% | 0.163074% | 0.068121% | 0.068121% |
| 25,088 | 0.592849% | 0.592849% | 0.000000% | 0.000000% |
| 32,768 | 4.375561% | 0.000000% | 5.128604% | 0.000000% |
| 33,280 | 0.000000% | 0.000000% | 1.841045% | 0.000000% |
| 44,032 | 5.499890% | 0.000000% | 9.353407% | 0.000000% |
| 45,056 | 3.881695% | 0.000000% | 5.199093% | 0.000000% |
| 49,152 | 5.016221% | 0.000000% | 5.664065% | 0.000000% |
| 65,536 | 6.866043% | 0.000000% | 14.080670% | 0.000000% |

These are proved circuit charges. A zero extra saving means the best price was already attainable without the cycle. The comparison does not establish a lower bound on matrix multiplication, a reduction in memory traffic or a GPU speedup. In particular it is not a timing comparison against a LITA implementation.

## Coordinated restrictions on nine torsors

Take either [projected grid](projected-grid.md#the-construction), with $p=12$ or $14$. In a row each omitted triple $O_h$ specifies one index in the two slots other than $h$. The centers $C_0,C_1,C_2$ partition the nine labels. Since $O_h$ avoids $C_h$, at least two labels of $O_h$ have the same center. Select the last two in that center in increasing label order, and put the remaining digit third. The three selected pairs belong to distinct centers since each center contains three labels.

A label has physical values $0,1,\ldots,t$. Its two partners exclude 0 and 1 in slot order. If the active partner excludes $r$, a digit chooses one of the other $t$ values $x$. In the center use $e_x-e_r$ and in the partner use $e_x$. Use the same ordering of the index in both occurrences. The digit corresponding to $1-r$ is exceptional. The other $t-1$ digits are ordinary, identified with $2,\ldots,t$ by the chosen origins.

Restrict each index to the same ordered subset of its $t^3$ digits. This is a coordinate embedding with zeros elsewhere. The mixed terms still vanish by the centered sections, and each surviving diagonal still has the identity pairing on its selected coordinates. Two useful choices with $a$ marked ordinary values are

* **Square deletion** removes both-marked first pairs for every third digit, leaving $q=t^3-a^2t$.
* **Ordinary third** removes pairs of marks containing the first mark if the third digit is ordinary. There are $2a-1$ ordered pairs to remove, leaving $q=t^3-(2a-1)(t-1)$.

The [counter](marked_grid.py) uses the same tests on physical points. An ordinary point determines its digit. A sum coordinate at $r$ admits an exceptional digit, which can never create a deletion. A partner at its excluded point is always absent. These observations prove the physical support test in both directions. Keep only points used by all three slots, counting them as $R$.

A join of two sums in slot $s$ costs one addition per address on their common active coordinates where both children are present and some completion survives all three slots. For square deletion fill every common omission by one fixed unmarked ordinary value. For the second rule fill each such label by the exceptional point excluding $s$. This is possible because every label omitted in slot $s$ has $s$ as a partner. The replacement preserves the two children and can only help the other slots. It introduces neither an exclusion for them nor an ordinary third digit. Thus the single completion is an exact existence test. The counter groups ordinary values by multiplicity. An [independent check](marked_grid_check.py) builds the literal support of every section from its columns and projects by taking the union over **all** completions at $t=3,4$. It verifies both rules on both grids.

For the leaf transforms it is always safe to zero-extend and use the [previously pruned circuit](live-fibres.md). Square deletion admits another upper bound. Within each slot the partner axes carry one selected pair and one other digit, hence $q$ possibilities. At each, transform the lone center axis first at cost $(t^2-a^2)(t-1)$. The two paired center axes then cost
$$
 (t+1)\big[t(t-1)-a^2+(t+1)(t-1)-a^2\big].
$$
For either sum direction $a$ marked fibres lose $a$ summands apiece. At least one ordinary digit remains unmarked. Thus across the $p$ leaves one may use the smaller of the old bound and
$$
 pq\big[(t-1)((t+1)^3-t^3)-(3t+1)a^2\big].
$$
Add the respective join counts. For the test slot add $R-pq^2$ by [transposition](projected-grid.md#project-the-occupied-points-before-forming-sums) after pruning. Every test input is needed by the direct sum identity. The resulting charges are denoted by $L,M,Z$.

## Transport and placement inside a product

The grid parameters $(p,q)$ count independent products and digit capacity per dimension. For the cycle $p=1$, $q=2t^2$ since the eight rows together make one product. The other grids have $p=12,14,23,24$ with $q=t^3$ before restriction. Use [the order-two change of coordinates](transported.md#give-both-sides-the-order-two-changes) on $j$ extra binary factors, where $0\le j\le4$. For a point product of format $i\times h$ by $h\times i$ put
$$
 Q=2^jq,\quad D=7^j-4^j,\quad E=jpq^24^j/4.
$$
The transported counts are
$$
 R'=7^jR,\quad B'=4^j(L+M)+2RD+2E,\quad Z'=4^jZ+2RD+E.
$$
Indeed each external basis change acts on one of the extra factors and commutes past the digit maps. Pay once on each original input or test, counting $pq^2 4^{j-1}$ blocks per factor. Each inner step costs $6ih$ for both inputs and $6i^2$ for the transposed output. The geometric sum over the steps is $D/3$. Thus at real component width $w=1$ or $2$ the batch costs
$$
 J=R'f(i,h,i)+w(B'ih+Z'i^2)
$$
and covers sizes through $(Qi,Qh,Qi)$. Here $f$ uses the chosen coordinates and the unbatched square or [rectangular point prices](broad_cover.py). For $p=23,24$ only the square sum $B'+Z'$ is used.

The [finite search](cycle_prices.py) uses $4\le t\le64$ for the cycle and $4\le t\le42$ for the other grids. For $p=12,14$ it permits $0\le a\le\min(3,t-2)$ for square deletion and $a=1,2$ for ordinary third. For $p=24$ it includes the centered variant.

* For a square step of side $d$ with $r$ products and $A$ map operations, use $v=\lceil n/d\rceil$. Charge $wAv^2+\lfloor r/p\rfloor J+\min(J,(r\bmod p)f(v))$ with point side $\lceil v/Q\rceil$. A short group can be filled with zeros. The cycle can also act alone on the whole core.
* For the [Hopcroft–Kerr split](transported.md#the-two-optimizations) let $x=\lceil n/3\rceil$, $y=\lceil n/2\rceil$, $h_0=\lceil n/6\rceil$. Pay $w(34xy+21x^2)$ and evaluate 15 products of format $(x,y,x)$. One batch of 12 or 14 uses $i=\lceil x/Q\rceil$, $h=\lceil y/Q\rceil$. Evaluate the rest individually at $f(x)+4f(h_0)+wx^2$ or by the cycle. All 15 may also use the cycle.
* Keep the [paired option](transported.md#paired-real-products) for complex inputs. Of three real products, split two into seven products each, paying $30y^2$ for the two steps. Group 12 or 14 of the resulting products. Pay also for any leftovers, the third real product and the conversion.
* Ordinary unbatched recursion may precede the grid. After computing Cartesian and encoded tables separately, charge the exterior $9n^2$ for the encoded choice. Apply the same rule at the actual core side when peeling a rim.

At fixed $Q$ the square grid price changes only after multiples of $Q$. With equal capacities the rectangular price changes only after multiples of $2Q$ or $3Q$. The suffix sweep records the cheapest covering endpoint including the final clipped endpoint. Oversizing is legal by padding. The verifier reconstructs the printed core plans independently of the sweep. In the sample file the prefix gives core side, tile width (zero for no rim) and mode (0 real, 1 Cartesian, 2 encoded). The grid tuple gives method, $t$, restriction and $j$. Negative restrictions mean ordinary third with $a$ the absolute value. The suffix after the tuple gives the point side or the two rectangular sides.

## A close case at 19,456

Here $x=6486$, $y=9728$. Use 14 rows at $t=9$ with one mark and ordinary third. This leaves $q=721$, just enough for $9q\ge x$ and $14q\ge y$. The remaining product uses a cycle at $t=19$ with $q=722$. There are no transported steps. Both have the same point format $(9,14,9)$.

| Method | $R$ | $L$ | $M$ | $Z$ |
|---|---:|---:|---:|---:|
| 14 rows | 980,585,425 | 1,933,803,384 | 1,934,524,475 | 2,908,847,088 |
| Cycle | 81,934,864 | 95,477,460 | 95,477,460 | 196,927,648 |

The real point price is 2,187. The encoded price is $3\cdot2187+2\cdot9\cdot14+2\cdot9^2=6975$. In particular the real price for the two batches and the outer maps is
$$
 2{,}867{,}566{,}248{,}837+219{,}203{,}006{,}976+34xy+21x^2
 =3{,}089{,}797{,}945{,}401.
$$
In encoded coordinates the complete price is
$$
 8{,}285{,}635{,}188{,}099+651{,}518{,}595{,}216+2(34xy+21x^2)+9n^2
 =8{,}946{,}617{,}985{,}915.
$$
The corresponding unbatched costs are 3,096,138,403,328 and 8,952,716,684,800. Only 0.068121% remains in the complex case. At real order 44,032 a different effect matters. The full core ties. Choosing side 44,000 and tile width 32 lowers the cost by 5.499890%.

## Unequal capacities at 14,848

The two free indices need $x=4950$ positions while the inner one needs $y=7424$. On a point of format $(5,8,5)$ the free indices need $\lceil4950/5\rceil=990$ digits each. The inner index needs only $\lceil7424/8\rceil=928$. Charging every index for the same digit set wastes part of this difference.

Use the 14-row grid at $t=10$. Apply square deletion with one mark on $O_0,O_1$ and two marks on $O_2$, the contracted index. This leaves 990, 990 and 960 digits respectively. Duality only needs the **two occurrences of each index** to agree. It places no requirement on different indices. For the leaf transforms use the pruned, zero-extended bound. The transpose adjustment remains $R-14\cdot990^2$ because the test reads the two free indices. With all completions counted as before the parameters are
$$
 (R,L,M,Z)=(2318592958,4549782776,4554291149,6892115120).
$$
The price of a $(5,8,5)$ point in the three-point coordinates is 1,255. The fifteenth rectangle uses the cycle at $t=25$, capacity 1,250 and point format $(4,6,4)$. Adding the two batch prices, the outer maps and conversion gives
$$
 3{,}982{,}765{,}832{,}290+298{,}084{,}687{,}744+2(34xy+21x^2)+9n^2
 =4{,}286{,}362{,}711{,}370.
$$
This saves 0.113910% against 4,291,250,875,670. With equal capacities only, the finite search ties here.

The search offers this additional rule for both $p=12,14$ at every tested digit length and $j=0$. Its tag is **inner**. Put $Q=t^3-t$, $Q_{\rm in}=t^3-4t$ and take $i=\lceil x/Q\rceil$, $h=\lceil y/Q_{\rm in}\rceil$. The rectangular price therefore changes only after multiples of $3Q$ or $2Q_{\rm in}$. This option is present on both sides of the comparison that isolates the cycle.

## Covering every order claimed

The finite check first prices every core side through $N=65536$ and verifies the tables are nondecreasing. Write $C$ for the candidate core table including all unbatched options. Use the [rim lower bound](batch-only.md#all-intermediate-integers-below-65536) $p(h)$ per unit area at thickness $h$. Bisect the possible reference core sides into intervals $[a,b]$. For target saving $\delta$ it suffices to verify one of the following inequalities on each interval.
$$
 F(a)-C(b)\ge\delta F(n)
 \qquad\text{or}\qquad
 C(n)\le (1-\delta)\left[F(a)+(n^2+na+a^2)p(n-b)\right].
$$
The first keeps the optimal reference rim and saves enough on the core alone, since $G(n)\le F(n)$. The second pays for the whole candidate using a lower bound on the reference. Check **each integer** in every claimed finite band. For the multiples of 512 the checker also allows exact optimization of both rims if the interval test is inconclusive. All comparisons use integers, independently of the rounded percentages in the tables.

For larger orders we retain the [347 interval witnesses](batch-only.tsv) and the [unbounded proof](batch-only.md#from-a-finite-list-of-grids-to-all-orders). They already give 4% throughout the complex range from $N$, 1% throughout the real range from $N$ and 4% throughout the real range from $98{,}304$. The only further obligation is to cover the eight real multiples of 4,096 in between. For each row use the unmarked square grid at outer base $d$ with point side $k$. The price includes the outer maps and the short final group.

| Order | $d$ | $p$ | $t$ | $j$ | $k$ | Real operations |
|---:|---:|---:|---:|---:|---:|---:|
| 65,536 | 4 | 24 | 14 | 0 | 6 | 81,441,176,740,480 |
| 69,632 | 4 | 24 | 13 | 0 | 8 | 96,268,330,058,752 |
| 73,728 | 4 | 24 | 11 | 1 | 7 | 110,261,847,031,664 |
| 77,824 | 4 | 24 | 13 | 0 | 9 | 131,514,431,671,600 |
| 81,920 | 4 | 24 | 12 | 1 | 6 | 144,429,315,481,216 |
| 86,016 | 24 | 14 | 8 | 0 | 7 | 171,613,616,768,244 |
| 90,112 | 22 | 14 | 8 | 0 | 8 | 195,329,499,660,032 |
| 94,208 | 4 | 24 | 15 | 0 | 7 | 217,095,560,317,984 |

For every row the displayed bill $U$ satisfies
$$
 (200U+192\cdot 8n^2)^{331}\le(96\cdot9)^{331}n^{913}.
$$
Thus $U\le0.96(4.5n^{913/331}-8n^2)\le0.96G(n)$ by the [reference floor](batch-only.md#bound-on-unbatched-recursion-at-every-larger-order). This completes the proof with no extrapolation from samples.

## Reproduction

Run the checks sequentially in this directory with standard-library Python 3.11 or later. The first verifies the signed cycle including all 262,144 coefficients at $t=2$. The second tests the projections directly and checks all 78 unequal-capacity records across both kinds of step boundary. The third checks finite coverage and the eight additional orders. The fourth verifies the reference induction and regenerates the unbounded cover.

~~~sh
python3 -B -S cycle_eight.py
python3 -B -S marked_grid_check.py
python3 -B -S cycle_prices.py --report
python3 -B -S batch_only.py --intervals
~~~

For another specific order up to 65,536 pass it as a positional argument to the third command. For larger orders the fourth command accepts an additional option such as `--plan 131072`. The latter returns a certified schedule, which can cost more than the best available plan.
