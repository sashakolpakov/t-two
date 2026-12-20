# How much does the torsor construction save at practical orders?

**Every multiple of 128 from 3,456 improves in both fields.** This covers the 481 multiples of 128 between 4,096 and 65,536 and continues without an upper cutoff. The four former ties there are resolved by [three constructions](#three-constructions-for-the-remaining-multiples-of-128). They restrict the digit pairs in a cycle, concentrate padding on the last contracted position, or split a border into six simultaneous panels.

The following are sufficient bounds against the same optimized **unbatched** reference. Each percentage is a fraction of the reference charge for a single exact dense matrix product.

| Orders | Real saving at least | Complex saving at least |
|---|---:|---:|
| Every multiple of 4,096 | 4% | 4% |
| Every power of two from 2,048 | 3.75% | 4% |
| Every multiple of 2,048 | 1% | 3% |
| Every multiple of 1,024 from 4,096 | 1% | 0.57% |
| Every multiple of 512 from 3,584 | 0.59% | 0.36% |
| Every multiple of 512 from 1,536 | 0.17% | 0.15% |
| Every multiple of 256 from 3,584 | 0.23% | 0.03% |
| Every multiple of 128 from 3,456 | 0.09% | 0.03% |

### Every integer order

| Guaranteed saving | Every real order from | Every complex order from |
|---|---:|---:|
| 0.01% | 3,686 | 15,514 |
| 0.10% | 33,619 | 16,647 |
| 1% | 38,644 | 25,214 |
| 2% | 98,304 | 38,642 |
| 3% | 98,304 | 38,665 |
| 4% | 98,304 | 50,419 |

### Which multiples of 128 still tie?

From 1,536 onward, the only ties among multiples of 128 are 1,664, 1,920, 2,176, 2,432, 2,816, 2,944 and 3,328. The list is the same in both fields. At every other multiple of 128 in this range the saving is at least 0.01%. The [sample file](cycle-samples.tsv) records both fields at each tie. A tie leaves other constructions open. Without divisibility constraints, the real price ties at 3,685 and the complex price ties at 15,513, immediately before their respective guarantees. At order one the real reference already uses one multiplication, so a strict saving at every positive order is impossible.

## What the comparison measures

Use the [unbatched price and rim](batch-only.md#identical-arithmetic-and-recursion-choices) unchanged. Each side gets the same 179 square steps, including 28 pinned LITA bases, the 328-operation order-four maps, the rectangular split, classical stopping, three-real-product conversion and optional three-point coordinates. Both optimize the core and a common tile width for its rim. Charge one per real addition, subtraction, product or fixed nonunit scaling. Signs and copies are free. A fused multiply-add counts as two. Costs include padding, input and output maps, conversions and assembly for one exact square product.

Write $F(n)$ for the best unbatched core and $G(n)$ for the reference after allowing the rim. A candidate may use one torsor grid stage per path through the core. For a tiled rim every tile uses $F$. The candidate may also use one six-panel grid or one cycle on each of the three rectangular border products. If the reference picks a tiled rim, either grid border can be used inside that same reference core. All the original tile and merge costs are retained. The [sample file](cycle-samples.tsv) reports three bills at each order.

* **Unbatched** is $G(n)$.
* **Without cycle** adds the projected and weighted grids, coordinated restrictions, mixed group sizes, shared triples, partial contracted coordinates, six-panel borders, transported changes and the option to place a grid below ordinary recursive steps.
* **With cycle** also permits [the six-label construction](cycle-eight.md), directly, in rectangular products, on leftover terms and on the three parts of the border. The cycle in the core permits shifted sections and disjoint digit cuts.

Both grid menus pay for the ten extra scalings at order four or the six extra additions at order five whenever they use shared triples. The reference and both grid menus use the same unbatched point costs. The total saving compares the first and third bills. The extra saving compares the second and third with the second as denominator. In particular the full saving cannot be attributed to the cycle alone.

| Order | Real total | Real extra | Complex total | Complex extra |
|---:|---:|---:|---:|---:|
| 1,024 | 0.000000% | 0.000000% | 0.000000% | 0.000000% |
| 1,536 | 0.172774% | 0.172774% | 0.568787% | 0.568787% |
| 2,048 | 3.755506% | 3.755506% | 4.107041% | 4.107041% |
| 3,072 | 5.291229% | 5.291229% | 5.547042% | 5.547042% |
| 3,456 | 4.511882% | 4.511882% | 4.893936% | 4.893936% |
| 3,685 | 0.000000% | 0.000000% | 0.465349% | 0.465349% |
| 3,686 | 0.038810% | 0.038810% | 0.725163% | 0.725163% |
| 3,687 | 0.293936% | 0.293936% | 0.978611% | 0.978611% |
| 3,688 | 0.547901% | 0.547901% | 1.230358% | 1.230358% |
| 4,096 | 5.457534% | 5.457534% | 5.661333% | 4.246008% |
| 5,952 | 0.057318% | 0.057318% | 1.603812% | 0.000000% |
| 5,956 | 0.726379% | 0.726379% | 0.777613% | 0.000000% |
| 6,144 | 6.911634% | 5.680487% | 5.809443% | 1.203672% |
| 8,192 | 7.143247% | 1.243303% | 4.933692% | 0.556977% |
| 9,828 | 3.871443% | 3.871443% | 0.253156% | 0.253156% |
| 10,000 | 8.325355% | 7.372773% | 4.660895% | 3.157313% |
| 11,392 | 4.288517% | 3.319745% | 0.206798% | 0.206798% |
| 13,312 | 1.871697% | 1.871697% | 0.578723% | 0.000000% |
| 14,848 | 3.249137% | 3.249137% | 1.162940% | 1.119153% |
| 15,513 | 3.545027% | 3.275545% | 0.000000% | 0.000000% |
| 15,514 | 3.614493% | 3.275543% | 0.035695% | 0.035695% |
| 15,552 | 3.486167% | 3.144259% | 0.040039% | 0.040039% |
| 16,384 | 6.111436% | 0.379703% | 6.313370% | 0.000000% |
| 16,640 | 0.394691% | 0.394691% | 0.030851% | 0.000000% |
| 16,647 | 0.946127% | 0.946127% | 0.149712% | 0.119098% |
| 16,768 | 2.834007% | 2.470669% | 0.549643% | 0.549643% |
| 19,456 | 1.125791% | 0.821713% | 1.100537% | 0.324394% |
| 24,576 | 6.431116% | 0.000000% | 6.856669% | 0.000000% |
| 25,088 | 0.592849% | 0.592849% | 0.381435% | 0.381435% |
| 25,200 | 0.653598% | 0.653598% | 0.279346% | 0.163900% |
| 25,205 | 0.651611% | 0.651611% | 0.503959% | 0.217342% |
| 25,206 | 0.651215% | 0.651215% | 0.565902% | 0.217342% |
| 25,214 | 0.648161% | 0.648161% | 1.044308% | 0.217348% |
| 25,223 | 0.644853% | 0.644853% | 1.562147% | 0.217625% |
| 32,768 | 6.698341% | 0.000000% | 7.044884% | 0.000000% |
| 33,280 | 1.567859% | 0.743583% | 2.972659% | 0.034497% |
| 33,536 | 0.291975% | 0.291975% | 1.932002% | 0.000000% |
| 33,600 | 0.079753% | 0.079753% | 1.933569% | 0.000000% |
| 38,644 | 1.341906% | 0.630642% | 2.131868% | 0.000000% |
| 44,032 | 6.059045% | 0.000000% | 9.353407% | 0.000000% |
| 45,056 | 5.742872% | 0.000000% | 5.697383% | 0.000000% |
| 49,152 | 7.030067% | 0.000000% | 7.367566% | 0.099968% |
| 65,536 | 7.122438% | 0.000000% | 14.080670% | 0.000000% |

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

The [finite search](cycle_prices.py) uses $4\le t\le64$ for the cycle and $4\le t\le42$ for the other grids. In the core it also permits [shifted section zeros](cycle-eight.md#moving-the-section-zeros) for odd cycle lengths, tagged **shift**. The cycle on the border keeps the original sections. For $p=12,14$ it permits $0\le a\le\min(3,t-2)$ for square deletion and $a=1,2$ for ordinary third. For $p=14$ it also permits the [hybrid rule](#a-grid-of-capacity-972-at-order-15552). For $p=24$ it includes the centered variant.

* For a square step of side $d$ with $r$ products and $A$ map operations, use $v=\lceil n/d\rceil$. Charge $wAv^2+\lfloor r/p\rfloor J+\min(J,(r\bmod p)f(v))$ with point side $\lceil v/Q\rceil$. A short group can be filled with zeros. The cycle can also act alone on the whole core.
* For the [Hopcroft–Kerr split](transported.md#the-two-optimizations) let $x=\lceil n/3\rceil$, $y=\lceil n/2\rceil$, $h_0=\lceil n/6\rceil$. Pay $w(34xy+21x^2)$ and evaluate 15 products of format $(x,y,x)$. One batch of 12 or 14 uses $i=\lceil x/Q\rceil$, $h=\lceil y/Q\rceil$. Evaluate the rest individually at $f(x)+4f(h_0)+wx^2$ or by the cycle. All 15 may also use the cycle.
* Keep the [paired option](transported.md#paired-real-products) for complex inputs. Of three real products, split two into seven products each, paying $30y^2$ for the two steps. Group 12 or 14 of the resulting products. Pay also for any leftovers, the third real product and the conversion.
* Ordinary unbatched recursion may precede the grid. After computing Cartesian and encoded tables separately, charge the exterior $9n^2$ for the encoded choice. Apply the same rule at the actual core side when peeling a rim.

In the sample plans **shared** denotes a set of three aligned grid evaluations, **two** a group of two split products and **split** six split products forming fourteen triples. A multiplier in front of a grid counts groups.

At fixed $Q$ the square grid price changes only after multiples of $Q$. With equal capacities and full contracted positions the rectangular price changes only after multiples of $2Q$ or $3Q$. The suffix sweep records the cheapest covering endpoint including the final clipped endpoint. Oversizing is legal by padding. The verifier reconstructs the printed core plans independently of the sweep. In the sample file the prefix gives core side, tile width (zero for no rim) and mode (0 real, 1 Cartesian, 2 encoded). The grid tuple gives method, $t$, restriction and $j$. Negative numerical restrictions mean ordinary third with $a$ the absolute value. The suffix after the tuple gives the point side or the two rectangular sides.

## Mixing the group sizes

At child side $v$, a square outer step with rank $r$ has $r$ products to assign. Let $e_p$ be the least charge in the chosen menu to evaluate a group of $p$ products. Use single products, batches of $12,14,23,24$ and a two-product option. For the last, split each product by the seven-product formula. The resulting fourteen products fit one grid, giving
$$
 e_2=30w\lceil v/2\rceil^2+e_{14}(\lceil v/2\rceil).
$$
The without-cycle comparison uses $e_1=f(v)$ while the with-cycle comparison also allows a single cycle at $v$. The two-product and larger options use unbatched point kernels in both comparisons. At the same node the [partition cost](mixed_groups.py) is
$$
 D(0)=0,\qquad D(r)=\min_p\big(e_p+D(\max(0,r-p))\big).
$$
Each term pays for one full group. When the last group is short its unused products are zero. Removing one group from an optimal assignment proves the reverse inequality. This minimizes over disjoint groups with additive costs. The shared triples below are priced separately.

The recurrence also explains why a short computation suffices at large ranks. Choose $p_*$ minimizing $e_p/p$. If $D(r)=D(r-p_*)+e_{p_*}$ holds for $\max p$ consecutive ranks starting at or above $p_*$, it holds at the next rank. Substitute the equality in each predecessor of that next rank and use the same minimum again. This proves the continuation by induction. The checker compares the shortcut against exact capacity sums, allowing the last 23 excess positions, for 256 price lists at every rank through 1,024.

At real order 33,280 a simple example uses the 33,275 core of the order-five formula. Its 93 terms have side 6,655. Seven 12-product grids at $t=11,k=5$ and nine single cycles at $t=26,k=5$ cost
$$
 7\cdot1710752243950+9\cdot157063054525+1049\cdot6655^2
 =13{,}435{,}292{,}385{,}600.
$$
A border of width five costs another 33,221,427,475. This already beats the reference. The next construction improves the saving again.

## Reusing an encoded matrix across three grids

There is additional structure in the [rank-48 order-four formula](four-maps.md). Write its left, right and test forms as $A_i,B_i,Z_i$ after the 328-operation change of representatives. The 48 left forms partition into 16 triples with
$$
 \alpha A_i+\beta A_j=A_k .
$$
For example $-\tfrac12 A_0-A_{25}=A_{27}$. In the [list of all sixteen equations](triple_sharing.py) exactly five coefficients have magnitude different from one, and all are nonzero. Multiply $A_i,A_j$ by their respective coefficients and multiply $B_i,B_j$ by the reciprocal coefficients. This uses the product-one scaling freedom of each simple tensor. The test forms do not change. The outer map charge rises from 328 to at most 338 per component and matrix position. The verifier checks every equation and all 4,096 tensor coefficients after rescaling against the [pinned Lille tensor](https://fmm.univ-lille.fr/4x4x4.html).

Assign one triple per row position across three identical batches. All three positions must use the same digit order, origins, sections, padding and external changes. If $E$ is the resulting linear map from the list of left blocks to the list of retained point inputs, the aligned arrays satisfy
$$
 E(A^{(3)})=E(A^{(1)})+E(A^{(2)}).
$$
Thus evaluate the left digit map twice and form the third result by adding at each retained point. At point side $k$ this changes the bill of three copies of a batch from $3J$ to
$$
 J_{\rm shared}=3J-w\,4^j(L-R)k^2 .
$$
Here $L,R$ are the charges **before** transport. The new sum sits after the digit maps and before the internal binary steps. Hence there are $4^j$ copies. All three internal steps, external changes, right maps, products and transposed test maps remain charged. This is a reuse of a linear dependency across aligned encodings. The rank of the order-four factor stays 48.

Use either 14 triples plus two, or 12 triples plus four. A pair of leftover triples gives six products of side $v$. Split these six at order two, with $h=\lceil v/2\rceil$, paying $90wh^2$ for their maps. The same left map acts in each member of a triple. Each of the seven child indices therefore gives another triple, making fourteen, exactly enough for three shared 14-row grids of side $h$. Alternatively the last six products may be done singly. Four leftover triples may use two such splits, an ordinary batch of 12 or 14, or twelve single products. The new rule is available in both columns that allow grids.

## Fourteen triples in the order-five tensor

The same sharing principle works when the initial formula has too few disjoint relations. In the [Lille order-five decomposition](https://fmm.univ-lille.fr/5x5x5.html) write the 93 summands as $A_i\otimes B_i\otimes C_i$, with numbering from zero in the [pinned source](catalogue.py). Two repeated directions give
$$
 B_{55}=-B_{61}=-B_{85},\qquad C_{62}=C_{86}.
$$
Make the following replacements simultaneously, using the original forms on the right.
$$
\begin{aligned}
 A_{55}'&=A_{55}-A_{61}, & A_{85}'&=A_{85}-A_{61}, &
 C_{61}'&=C_{61}+C_{85}-C_{55},\\
 A_{62}'&=A_{62}+A_{86}, & B_{86}'&=B_{86}-B_{62}.
\end{aligned}
$$
All other forms stay unchanged. The first two subtractions insert opposite copies of the terms generated by the change to $C_{61}$. The last pair cancels by equality of the two test factors. Applying the change to the test in transpose takes two additions on product values. The full change costs six additions per position and component. We keep the original 1,031 additions and 18 scalings, so the outer charge is $1055wv^2$ for $v=\lceil n/5\rceil$. With no sharing this more expensive outer form is dominated by the original 93-product formula. The unbatched minimum is unchanged.

Now $A'_0-A'_{59}=A'_{66}$ and $A'_1+A'_{57}=-A'_{85}$ are two of [fourteen disjoint signed relations](five_triples.py). The checker verifies every coordinate of every relation and all $5^6=15{,}625$ coefficients before the changes, after them and after moving signs between corresponding left and right forms. Thus for $p=12$ or $14$ the three grids of $p$ terms each cost $J_{\rm shared}$. The other $93-3p$ terms can use the [group recurrence](#mixing-the-group-sizes). In the order-four construction the six or twelve remaining terms can likewise use individual cycles.

For example at complex order 25,205 take $v=5041$, $t=9$ with ordinary third and one mark, and point side seven. The grid capacity is $721\cdot7=5047$. A 14-term grid costs 2,730,256,635,281 and sharing discounts one left map by $98(1933803384-980585425)$. Use three shared grids, three independent grids and nine shifted cycles at $t=19$ with the same point side. Including exterior conversion gives
$$
\begin{aligned}
 &8{,}097{,}354{,}545{,}861+3\cdot2{,}730{,}256{,}635{,}281
 +9\cdot209{,}171{,}742{,}528\\
 &\qquad+2\cdot1055\cdot5041^2+9\cdot25205^2
 =18{,}230{,}006{,}409{,}591 .
\end{aligned}
$$
The reference at this order costs 18,322,343,430,092 after choosing a core of side 25,200 and a five-wide border.

## A grid of capacity 972 at order 15,552

Use $p=14$. In the two rows where all three omissions are center groups, use these ordered pairs of label indices instead of the default choice. Row numbers start at zero.

| Row | Pair in $O_0$ | Pair in $O_1$ | Pair in $O_2$ |
|---:|---:|---:|---:|
| 4 | (2,7) | (3,5) | (0,8) |
| 10 | (0,8) | (1,7) | (3,4) |

The **hybrid** rule deletes the ordered pair of physical values $(2,2)$ for every third digit, and $(2,3),(3,2)$ only for ordinary third digits. Thus $q=t^3-t-2(t-1)$. At an exceptional point where the center sums over digits one may still select the exceptional digit. For a common omission of a join in slot $s$, filling with the point excluding $s$ prevents any deletion involving that label and preserves the two children. This proves the same projection rule as for ordinary third. Keep the full pruned stem charges. The [literal test](marked_grid_check.py) also projects over every completion at $t=4$ and obtains $1{,}477{,}648$ retained points.

Assign the largest forward charge to the shared left map. This permutation is legal because the three digit index sizes agree. Rename the three omission columns and their corresponding indices, sections and trees together. Each slot still reads the two indices other than its omitted one. The left and right point factors multiply in their original order. Apply the transpose adjustment $R-14q^2$ to the new test column. The total forward cost is invariant and the sharing discount is largest for this assignment.

At $t=10$ we obtain
$$
 (q,R,L,M,Z)=(972,2307821434,4534120637,4526593206,6811688007).
$$
Use the order-four outer formula on blocks of side $3888=972\cdot4$. The encoded point cost at size four is 400. The three shared grids cost $3(400R+32(L+M+Z))-32(L-R)=4{,}221{,}894{,}723{,}904$. Use six single cycles with $t=18$ and point side six for the remaining terms. The total at complex order 15,552 is
$$
 4{,}221{,}894{,}723{,}904+6\cdot100{,}805{,}859{,}828
 +2\cdot338\cdot3888^2+9\cdot15552^2
 =4{,}839{,}125{,}448{,}952.
$$
The optimized unbatched reference costs 4,841,063,760,384. This construction also covers 15,514 by zero extension. There one can convert just the actual entries before extension and after extraction.

## A shared core and three rectangular border products

The same construction works at two orders that tied in the earlier menu. Let $k=6$ for complex order 25,088 or $k=8$ for real order 33,280. Use core $s=4096k$, border thickness $d=512$ and order $n=s+d$. Of the 16 triples assign 14 to three identical grids at $t=8,j=1$. Split the last two triples into three grids at $t=8,j=0$ as above. All six grids have point side $k$. Their untransported parameters are
$$
 (R,L,M,Z)=(378519960,748454910,748461196,1123311140).
$$
After the ten additional outer scalings, sharing saves $5w(L-R)k^2-10w(s/4)^2$ operations on the core. At complex order 25,088 this is 132,421,607,280. Omitting this saving would put the displayed circuit above the reference.

The three remaining products have shapes $(n,d,n),(d,s,n),(s,s,d)$. They are respectively the contribution of the last $d$ contracted indices everywhere, the first $s$ contracted indices in the bottom rows, and the first $s$ contracted indices in the top right. The latter two outputs and the core are disjoint. Merge the first output into their union for $wn^2$. Use a separate six-label cycle at $t=16$ for each product. Since $2t^2=512$, the point shapes at the complex order are $(49,1,49),(1,48,49),(48,48,1)$.

| Charge | Complex 25,088 | Real 33,280 |
|---|---:|---:|
| Three larger grids with sharing | 13,728,797,302,752 | 10,422,817,488,384 |
| Three smaller grids with sharing | 2,051,899,528,896 | 1,569,545,279,232 |
| Outer maps, six splits and core conversion | 32,652,656,640 | 24,192,745,472 |
| First border product | 728,714,270,347 | 434,177,995,225 |
| Second border product | 715,157,795,039 | 428,609,733,125 |
| Third border product | 700,668,347,040 | 422,053,073,536 |
| Border conversions | 5,778,702,336 | 0 |
| Merge | 1,258,815,488 | 1,107,558,400 |
| **Total** | **17,964,927,418,538** | **13,302,503,873,374** |
| Unbatched reference | 18,033,714,311,648 | 13,514,390,408,704 |
| Saving | 0.381435% | 1.567859% |

For a general cycle border the search permits $d=uQ$, $Q=2t^2$, $4\le t\le40$, $1\le u\le4$ and $8d\le n$. Round each point dimension up after division by $Q$. At point format $(i,h,j)$ pay $(2h-1)ij$ real operations or three times that plus $ih+hj+2ij$ in three-point complex coordinates. Charge the maps at $w(Lih+Mhj+Zij)$. For a complex border product of original format $(x,y,z)$ pay a further $3(xy+yz+xz)$ to convert the two inputs before padding and decode the output after trimming. The core and the border products each pay their full conversion cost. The sample tag **cycle(t,u)** in the tile field identifies this option. It is available only in the column allowing cycles, alongside the original tiled rim.

## Three constructions for the remaining multiples of 128

These constructions use the same reference. The first lowers the price of a single cycle. The next two are also available in the comparison without the cycle. The [digit checker](partial_lanes.py) and [panel checker](six_panels.py) reconstruct their costs.

### Deleting ordered pairs at 11,392

On the [six-label cycle](cycle-eight.md) take even $t$ and two **disjoint** subsets $X,Y$ of the $u=t-1$ ordinary symbols $3,\ldots,t+1$. Write $a=|X|$, $b=|Y|$, $d=ab$. In both bit blocks of every index delete $X\times Y$ from the ordered digit pairs. The new capacity is $q=2(t^2-d)$. This restricts each block identically in its two occurrences. The relabeling in the cancellation proof preserves the order of the two digits, so the mixed contractions still agree before signs.

In every leaf of slot $s$ one of its two active pairs runs from group $s+1$ to group $s-1$, modulo three. For each $s$ consider points with both labels of the first group in $X$ and both of the second in $Y$. The entire slot vanishes there. In the original grid the remaining two labels could have arbitrary values except for three cases, when both take the same exceptional value. Then the two exclusions cannot fit into an omission edge. The three dead sets are disjoint since $X$ and $Y$ are disjoint. We may save at least
$$
 D=3d^2\big[(t+2)^2-3\big]
$$
point products.

For the additions, consider one star at addresses where all five projected labels are ordinary. A leaf reads two disjoint pairs, so it disappears at $2du^3-d^2u$ such addresses. If $e$ of the four leaves disappear, the three original additions drop by $\min(e,3)\ge 3e/4$. Summing this inequality and counting two stars per slot saves at least $S=6(2du^3-d^2u)$ additions per forward map. Keep the entire original cost of the individual transforms and final joins. This saving concerns the star tables computed once per projected address, independent of the saving in point products.

Starting with the original $(R,L,M,Z)$, charge
$$
 (R-D,\ L-S,\ M-S,\ Z-S-D+4t^4-q^2).
$$
The last two terms in the output charge replace the old test dimension by $q^2$ in the transpose identity. Every test input is needed since the products span all outputs. Pruning can only lower the charges. The external basis changes use the reduced $q$ as well.

The **cut** plans use $1\le a\le5$, $a\le b\le10$, $a+b\le t-1$. The elementary estimate above covers even $t$ with no unused ordinary symbol. The next count handles both parities when $a+b<t-1$. At complex order 11,392 take $t=24$, $(a,b)=(1,6)$, one binary step and point side five. The capacity is 11,400. This removes 72,684 points and saves 871,056 forward additions per slot. Including conversion the bill falls from 2,071,691,998,701 for this cycle without deletions to **2,070,718,282,401**. The optimized unbatched bill is 2,071,515,533,238. The more precise projection below brings the cost at the same parameters to 2,067,231,688,701.

### Counting all projected sums after restriction

The estimate above deliberately leaves many sums in the bill. The [refined count](cycle_projection.py) works for both parities and gives a real saving at 3,686, where the previous search tied the reference.

Reserve at least one ordinary symbol outside $X\cup Y$. Split each label into six classes. The first three are its exceptional symbols named by the slot excluded, the last three are $X,Y$ and the remaining ordinary set. Their multiplicities are $1,1,1,a,b,t-1-a-b$. On the odd cycle the first two exceptional names exchange on group 0, according to the [translated sections](cycle-eight.md#moving-the-section-zeros).

At any of the $6^6$ class words, remove a leaf if any active label excludes its slot. Remove it also if either ordered pair takes values in $X\times Y$ and **neither axis in that pair has been translated**. At ordinary symbols the original two one-axis maps select the corresponding digits up to nonzero scalars. This is why that pair must contribute zero. Translation can add a pivot value to an ordinary one, so the second test is skipped on a pair touching any translated axis. The count is an upper bound even if further zeros occur.

Retain a point when all three slots have at least one remaining leaf. Multiply by the class multiplicities and add to get $R'$. For each slot charge a final addition where both stars survive. A star omits its own label, so to count its projected additions fix that label to **one** unused ordinary symbol, with multiplicity one. This keeps the star and cannot eliminate a surviving leaf in any slot. The completion witnesses precisely the projections of our retained set. If $m$ of the four leaves remain there, add $\max(0,m-1)$ per projected address. Write $H_s'$ for the two star charges and final joins in slot $s$. A nonunit weight in the odd construction still forces at most one leaf per star in its responsible slot. The original scaled copies therefore suffice.

Let $H$ be the [original join count](cycle-eight.md#arithmetic-count). Keep the full cost of leaf preparation. The new charges from the original or shifted circuit are
$$
 L'=L-H+H_0',\quad M'=M-H+H_1',\quad
 Z'=Z-H+H_2'+R'-R+4t^4-q^2 .
$$
The last correction replaces both dimensions in the test transpose. The [independent check](cycle_projection_check.py) reads the actual digit columns at $t=4,5,6$ and projects by taking the union over every completion. It also checks the unchanged full-grid charges for $4\le t\le64$.

For real order 3,686 take $t=25$, $(a,b)=(1,10)$ and point side three. Then
$$
 (q,R',L',M',Z')=(1230,376148880,430860092,431872868,795650264).
$$
The capacity is 3,690. The total is $45R'+9(L'+M'+Z')=31{,}852{,}148{,}616$, against 31,864,515,366 with an optimized rim. At 3,685 the same reference family costs only 31,783,025,275 and the current search ties it.

### Concentrating the padding at 16,768 and 33,536

In a 14-row rectangular grid the different rows supply **independent** products. Permute the contracted digits separately in each row, with the same permutation in the two slots that read them. The three labels $0,3,4$ meet every contracted omission $O_2$ of the [fourteen rows](sparse_grid.py). Choose the first label in this list that belongs to $O_2$. This puts the restriction for all fourteen rows on just three physical coordinates.

Let $Q=2^jt^3$, $i=\lceil n/(3Q)\rceil$ and $h=\lceil n/(2Q)\rceil$. Fill the first $h-1$ contracted positions of the point product with all digits. In the last position keep only the first
$$
 m=\left\lceil\frac{\lceil n/2\rceil-(h-1)Q}{2^jt^2}\right\rceil
$$
ordinary values on the chosen label in each row. The other two digits and all binary factors are unrestricted. This covers the requested inner dimension. Use this rule for $h\ge2$ and $1\le m<t$. The test slot reads no contracted index.

At a chosen label the partner indicator is supported on those $m$ values. The center difference is supported there and at the partner's excluded value. Call $R_m$ the number of points with at least one surviving leaf in **each** of the three slots for this last position. The counter groups the two exceptional symbols separately. At the three chosen labels the ordinary choices have multiplicities $m$ and $t-1-m$. At other labels they have multiplicity $t-1$. Multiply the multiplicities and sum over surviving patterns. The independent test constructs supports from the actual columns of every one-label map, including its exceptional values.

Where a required input vanishes, the last contracted term can be omitted. This remains true after every binary step since every block mixed by the step uses the same restriction. Keep the full charges for all maps, including the test transpose. For a point with inner dimension $v$ use
$$
 P(v)=(2v-1)i^2
$$
in the real case, $3(2v-1)i^2+2iv+2i^2$ in three-point coordinates and one extra $i^2$ in Cartesian coordinates. The new point bill is
$$
 7^j\big[R_m P(h)+(R-R_m)P(h-1)\big].
$$
Compare it with the full recursive point option. For these **partial** plans the parameter after $t$ is $m$. The price sweep includes every change of $m$ at the boundaries $2Q/t$ apart, as well as the usual boundaries for $i$.

At both orders $t=8$, $i=11$, $h=17$, $m=3$, $R=378{,}519{,}960$ and $R_m=257{,}951{,}077$. The fifteenth rectangle uses the cycle at $t=20$. Both grids have $j=0$ in the complex case and $j=1$ in the real case.

| Inputs and order | Full circuit before restriction | Saved per point removed from the last position | After restriction | Unbatched |
|---|---:|---:|---:|---:|
| Complex 16,768 | 6,030,994,093,795 | 748 | 5,940,808,569,311 | 5,973,642,251,016 |
| Real 33,536 | 13,942,779,685,632 | 1,694 | 13,738,535,997,830 | 13,778,766,595,416 |

For $t=8$ there is an additional choice, tagged **208**. Three ordinary values on the chosen label give $3\cdot8^2=192$ contracted digits. At a fourth ordinary value, allow just the first two ordinary values on the least-numbered other label of that row's $O_2$. Leave the final digit unrestricted. This supplies $192+2\cdot8=208$. To count the support, represent each row by two pieces and take the union of their supports **within each input**. Use the original row for the sums. A piece supplies a zero test only and incurs no extra arithmetic. At each label the checker enumerates the nine physical values and intersects the surviving masks, summing multiplicities for equal states. It gives $R_{208}=275{,}436{,}236$. The sweep now also checks the extra inner endpoint $2\cdot2^j((h-1)8^3+208)$.

At real order 33,600 take the same $i=11,h=17,j=1$ as at 33,536. The last position needs exactly $(16800-16\cdot1024)/2=208$ digits. The bill is 13,768,189,884,267. This extends the range of the same scheme through the end of the interval between the two nearby changes in the reference.

### Six simultaneous panels at 16,640

Use six labels with the [weighted sections](weighted-sections.md#one-change-of-section) and even digit length $t$. Each row below lists the omitted pair in each slot. The trees use zero-based row numbers.

~~~text
 02 13 45
 12 04 35
 03 24 15
 13 05 24
 04 25 13
 14 35 02

 (((5,3),1),((4,2),0))
 ((((5,4),3),(2,1)),0)
 (((5,3),(4,2)),(1,0))
~~~

Only the six diagonal choices partition the labels among the $6^3$ mixed choices. Every other choice vanishes by a repeated omission. This yields six independent products with $t^2$ digits per index. Count each join by filling its common omissions with ordinary symbols, as in the [projection argument](section-total.md#what-one-weighted-grid-costs). Each forward map pays a further $6(t-1)((t+1)^4-t^4)$ for the leaf transforms. At $t=16$ this gives $R=30{,}121{,}236$ and forward charges $33{,}988{,}590$, $53{,}107{,}500$, $53{,}107{,}500$. Permute the slots together with the sections and trees to apply the cheapest map to the largest area. The actual output slot always pays the transpose adjustment $R-6t^4$ times the point output area per real component.

Choose a core $s=n-t^2$ with $8t^2\le n$ and even $8\le t\le24$. In each border product split the two long axes into six boxes, using every factorization of six. Round the three box dimensions up after dividing by $t^2$ to get the point format $(i,h,k)$. At each point pay $(2h-1)ik$ in real arithmetic, or three times that plus $ih+hk+2ik$ in three-point coordinates. Charge the maps at their respective areas. If the contracted dimension was split $b$ ways, add $b-1$ merges of the original rectangular output. A single conversion charge of $9n^2$ covers the full complex product since the core, panels and final merge all use the same coordinates.

At complex order 16,640 choose the 16,384 core. The three panels have the following full charges including split merges.

| Original format | Split counts | Point format | Real operations |
|---|---|---|---:|
| (16640,256,16640) | (1,1,6) | (65,1,11) | 209,159,724,936 |
| (256,16384,16640) | (1,2,3) | (1,32,22) | 203,646,760,648 |
| (16384,16384,256) | (3,2,1) | (22,32,1) | 203,646,629,576 |

The core already includes $9s^2$ for conversion. Add $9(n^2-s^2)$, the three panel bills and $2n^2$ for the final merge to 5,228,371,513,600. The result is **5,845,454,495,256** against 5,847,258,431,400. The tile tag is **six(16)** in both grid menus.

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
Against the unbatched costs of 3,096,138,403,328 and 8,952,716,684,800, these two circuits already save arithmetic. The complex example saves 0.068121%. The sample table uses the cheaper partial contracted position with $t=9,m=4$ and a shifted cycle for the remaining product. This lowers the prices to 3,061,282,345,554 and 8,854,188,761,130 respectively.

At real order 44,032 the selected plan uses a core of side 44,000 with a tiled border of width 32. Combining 14 shared triples with two split triples costs 27,477,668,693,860 including the border, a saving of 6.059045%.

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
This saves 0.113910% against 4,291,250,875,670 using the original cycle. Moving the section zeros on the fifteenth rectangle reduces its cost to 296,402,784,128. The full bill falls to 4,284,680,807,754, saving 0.153104%. The table uses the further improvement to 4,241,346,194,864 from a partial contracted position with $m=5$ at $t=10$ and an ordered cut of sizes $(1,6)$ in the shifted cycle.

The search offers this additional rule for both $p=12,14$ at every tested digit length and $j=0$. Its tag is **inner**. Put $Q=t^3-t$, $Q_{\rm in}=t^3-4t$ and take $i=\lceil x/Q\rceil$, $h=\lceil y/Q_{\rm in}\rceil$. The rectangular price therefore changes only after multiples of $3Q$ or $2Q_{\rm in}$. This option is present on both sides of the comparison that isolates the cycle.

## Covering every order claimed

The finite check first prices every core side through $N=65536$ and verifies the tables are nondecreasing. Write $C$ for the candidate core table including all unbatched options. Use the [rim lower bound](batch-only.md#all-intermediate-integers-below-65536) $p(h)$ per unit area at thickness $h$. Bisect the possible reference core sides into intervals $[a,b]$. Write $U(n)$ for a feasible whole-order price, initially $C(n)$. For target saving $\delta$ it suffices to verify one of the following inequalities on each interval.
$$
 F(a)-C(b)\ge\delta F(n)
 \qquad\text{or}\qquad
 U(n)\le (1-\delta)\left[F(a)+(n^2+na+a^2)p(n-b)\right].
$$
The first keeps the optimal reference rim and saves enough on the core alone, since $G(n)\le F(n)$. The second pays for the whole candidate using a lower bound on the reference. If necessary, improve $U(n)$ with a cycle border, a six-panel border or a tiled rim of thickness $h$ and tile side $h$. For the latter, $a=\lceil n/h\rceil$ gives $3a^2-3a+1$ tiles and $2a^2-5a+2$ merges of area $h^2$, plus the final merge of area $n^2$. Test $1\le h\le\lfloor n/8\rfloor$. The lower bound for the reference still allows **every** legal tile width. Check **each integer** in every claimed finite band. If the interval bound is inconclusive, minimize the reference over every legal core side and tile width. Compare the candidate directly with that optimum. The checker applies the stronger targets in the table for multiples of 128 and tests the complete list of ties.

When the reference uses a tiled border with core side $s$, one more feasible price is $G(n)-F(s)+U(s)$ with a cycle or six-panel border on the smaller core. The tag **+rim(s,b)** denotes this case. For example at real order 5,956 the reference uses side 5,952 with unit tiles. A six-panel border at $t=12$ applied to that core replaces 121,290,638,904 by 121,221,117,552. The outside tiles and merges still cost 850,755,184. The new total is 122,071,872,736. This reuse closes the four gaps at 5,953 through 5,956. All comparisons use integers, independently of the rounded percentages in the tables.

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

The [integer check](restricted_check.py) compares every output with direct multiplication on fixed random inputs. It tests a restricted cycle of order 30, six simultaneous products of order 4, and two batches of fourteen rectangular products of shapes $(8,12,8)$ and $(27,45,27)$. The structural counts are checked separately.

Run the checks sequentially in this directory with standard-library Python 3.11 or later. The checks cover the signed cycle including all 262,144 coefficients at $t=2$, the shifted sections, the literal grid projections, all 78 unequal-capacity records, the grouping recurrence, and the shared left maps. The price sweep checks finite coverage and the eight additional orders. The interval check verifies the reference induction and the unbounded cover. The sample check reconstructs four examples from their component charges. The two triple checks download the pinned Lille tensors of orders four and five by default. For offline verification, pass each check its corresponding compressed file with the option `--source PATH`.

~~~sh
python3 -B -S cycle_eight.py
python3 -B -S cycle_shift.py
python3 -B -S cycle_projection_check.py
python3 -B -S partial_lanes.py
python3 -B -S six_panels.py
python3 -B -S restricted_check.py
python3 -B -S marked_grid_check.py
python3 -B -S mixed_groups.py
python3 -B -S triple_sharing.py
python3 -B -S five_triples.py
python3 -B -S cycle_prices.py --report
python3 -B -S batch_only.py --intervals
python3 -B -S cycle_samples_check.py
~~~

To compare all 146 exported rows, redirect the output of the price sweep with `--report` to a file and pass its path to `cycle_samples_check.py --log PATH`. For another specific order up to 65,536 pass it as a positional argument to the price reporter. For larger orders `batch_only.py` accepts an additional option such as `--plan 131072`. The latter returns a certified schedule, which can cost more than the best available plan.
