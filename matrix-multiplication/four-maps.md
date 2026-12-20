# A saving at every real order from 259 through 65,536

The [subsequent fibre pruning](live-fibres.md) extends the real comparison without an upper cutoff and gives both sides the three-point coordinates in the complex comparison. The results here isolate the change in the order-four maps.

The two real ties at 8,192 and 65,536 had the same cause. The optimal schedule chose a rank-48 order-four outer formula and a grid of small products. It bypassed all the revised large maps. We shorten **that same order-four formula** and keep its rank and its input and output bases fixed.

With the complete [grid, recursion and remainder choices](transported.md#the-two-optimizations), the following comparisons hold for every integer order in the stated ranges. Each price counts additions, subtractions, real multiplications and nonunit fixed scales. Copies and signs are free. Complex prices start and finish in Cartesian coordinates and include all conversions. These are exact circuit comparisons. They give no timing, memory-traffic or numerical-stability guarantee.

| Inputs | Reference | Covered orders | Minimum guaranteed reduction |
|---|---|---:|---:|
| Real | $B_4$ | 259–65,536 | 0.0075% |
| Real | $B_4$ with shared pairs | 259–65,536 | 0.0039% |
| Complex | $B_4$ with shared pairs | Every $n\ge165$ | 0.02% |

Both sides have the same 179 square steps, the same external order-two basis changes, the same rectangular branch, the same five square grids, the same 12- and 14-row rectangular grids and, for complex inputs, paired real products. The single optional rim and the point recursions are also shared. The base reference $B_4$ uses the T maps and spends 700 linear operations at order four. The stronger reference shares proportional pairs there, bringing that charge to 344. The candidate takes the [revised margins and reversed-edge differences](transported.md#what-changes-in-the-linear-maps), the 328-operation order-four maps below, and for complex inputs the option of [three-point coordinates](eisenstein.md#a-three-point-tensor-with-four-additions).

## What comes from the torsor

Start with the [Lille order-four tensor](https://fmm.univ-lille.fr/4x4x4.html) after the existing [compatible shears and term normalizations](tile_basis.py). For each of its 48 terms
$$
 A_r\otimes B_r\otimes C_r
$$
the triples $(uA_r,vB_r,(uv)^{-1}C_r)$ with $u,v\in\mathbb Q^\times$ are representatives of the same term. Their product-one rescalings act freely and transitively. Our choices use only positive rationals. The freedom matters because a scaled intermediate value can feed several terms.

1. **Share proportional pairs in a slot.** For every pair of wires $i<j$ used in a row with coefficients $a,b$, count the key $(i,j,b/a)$. When the same key occurs more than once, replace each occurrence $aX_i+bX_j$ by $aY$ with $Y=X_i+(b/a)X_j$. Select the most frequent key, preferring a unit ratio on ties, until no pair repeats. A fixed scaling is charged once per slot, wire and nonunit magnitude, including scales used inside the new pair definitions.
2. **Choose representatives using the other terms.** Freeze the pair definitions. For a term temporarily remove its three final rows from the scale counts. In each slot collect 1 and all positive multipliers that make one surviving row coefficient a unit or match a paid scale on its wire. Try the resulting choices in any two slots, forcing the last multiplier by the product-one constraint. Accept only strict decreases in the number of distinct paid scales. Repeat passes until no choice wins. Termination follows from the integer cost. This gives a feasible circuit, with no optimality assertion.

The [exact checker](four_maps.py) finds eleven improving changes. It applies the three circuits to all coordinate vectors, verifies proportionality and product one term by term, reconstructs all $16^3=4096$ coefficients of $\operatorname{tr}(ABC)$, and tests every coordinate of the transposed output map. The third map adds $48-16=32$ additions on transposition.

| Circuit | Forward additions by slot | Scales by slot | Total additions | Total scales | Total linear operations |
|---|---:|---:|---:|---:|---:|
| Earlier order four | 168, 152, 152 | 76, 58, 62 | 504 | 196 | 700 |
| Share proportional pairs | 93, 70, 70 | 37, 19, 23 | 265 | 79 | 344 |
| Also choose representatives | 93, 70, 70 | 31, 15, 17 | 265 | 63 | 328 |

Of the 372 saved operations, 356 come from sharing and **16 from reweighting**. For example, at real order 65,536 all three versions choose the same 24-row weighted grid, digit length 14 and point side six with an outer order-four split. The rescaling alone saves $16\cdot16384^2=4{,}294{,}967{,}296$ operations, about 0.00527% of the shared bill. At 8,192 it saves $16\cdot2048^2=67{,}108{,}864$. These two examples separate the effect of choosing representatives from ordinary reuse of sums. Treating all fixed scales as free would remove this particular advantage.

## Proof across the practical range

Let $A(s)$ and $C(s)$ be the optimized whole-core prices for the reference and candidate at side $s$, before a rim. Write $G_A(n),G_C(n)$ for the two final prices after optimizing the optional rim. Each candidate tile is at least as cheap as its reference tile. For an optimizing reference core $s$ at order $n$, copying the same rim and changing the core proves
$$
 G_A(n)-G_C(n)\ge A(s)-C(s).
$$
The option of using a whole-order circuit and the monotonicity of $A$ imply
$$
 G_A(n)\le A(n)\le A(\min(65536,\lfloor8s/7\rfloor)).
$$
This also works for $s=n$. Every $n\ge293$ in range has $s\ge257$. It therefore suffices to check a single integer inequality per possible core, even when the two optimizers choose different remainders.

The [verifier](practical_cover.py) evaluates all 65,280 core sides from 257 through 65,536 using [integer endpoint minima](transported.md#reproduction). The digit-length tail starts at 41, with the two parities covered by polynomial inequalities. The verifier checks monotonicity and the tile comparison directly. The minimum of
$$
 \left\lfloor10^6\frac{A(s)-C(s)}{A(\min(65536,\lfloor8s/7\rfloor))}\right\rfloor
$$
is 75 for $B_4$ and 39 for the shared reference, first attained after rounding at sides 21,297 and 54,624 respectively. These are lower bounds on the optimized saving. The remaining 34 orders from 259 through 292 use the exact two rim minima and give at least 5,508 parts per million. At 258 all versions tie at 21,212,492 operations using a 256 core with unit tiles.

The real proof has a finite upper endpoint. For complex inputs the [induction and grid proof](transported.md#induction-for-unbatched-cores) applies without an upper endpoint. Replace 700 by 344 in the reference and by 328 in the candidate before composing each order-four step with the inner order-two changes. The verifier checks every map allowance, both induction intervals, both growth bounds, both early rim ranges and all grid inequalities again. For the matched reference the real and complex induction minima rounded down remain 968 and 5,659 parts per million respectively.

## Practical prices

Each numeric cost is a count of real scalar operations for one multiplication. Percentages use the reference named in the column. All rows allow the complete grid and rim search. Both optimizers can change their plans.

### Real

| Order | $B_4$ | Shared | Revised | Saved vs $B_4$ | Saved vs shared |
|---:|---:|---:|---:|---:|---:|
| 256 | 20,420,928 | 20,420,928 | 20,420,928 | 0.00000% | 0.00000% |
| 258 | 21,212,492 | 21,212,492 | 21,212,492 | 0.00000% | 0.00000% |
| 259 | 21,612,909 | 21,612,909 | 21,493,850 | 0.55087% | 0.55087% |
| 512 | 135,382,016 | 135,382,016 | 134,327,040 | 0.77926% | 0.77926% |
| 1,024 | 904,414,976 | 904,414,976 | 900,195,072 | 0.46659% | 0.46659% |
| 2,048 | 6,155,508,992 | 6,155,508,992 | 6,138,629,376 | 0.27422% | 0.27422% |
| 3,072 | 18,934,717,680 | 18,934,717,680 | 18,896,738,544 | 0.20058% | 0.20058% |
| 4,096 | 42,377,542,400 | 42,377,542,400 | 42,310,023,936 | 0.15933% | 0.15933% |
| 4,608 | 58,653,874,224 | 58,653,874,224 | 58,562,331,696 | 0.15607% | 0.15607% |
| 6,144 | 130,371,711,488 | 130,137,784,776 | 130,100,036,040 | 0.20839% | 0.02901% |
| 8,192 | 281,015,462,784 | 279,522,290,560 | 279,455,181,696 | 0.55523% | 0.02401% |
| 12,288 | 841,055,720,384 | 841,055,720,384 | 840,920,683,456 | 0.01606% | 0.01606% |
| 16,384 | 1,859,352,142,336 | 1,853,379,453,440 | 1,852,705,907,200 | 0.35745% | 0.03634% |
| 32,768 | 12,562,264,221,184 | 12,538,373,465,600 | 12,532,112,644,096 | 0.24002% | 0.04993% |
| 65,536 | 81,599,284,563,520 | 81,503,721,541,184 | 81,499,426,573,888 | 0.12238% | 0.00527% |

### Complex

The shared reference uses Cartesian coordinates, including the option of three real products. The next column grants it the three-point coordinates as well, leaving its maps unchanged. Comparing the last two prices isolates the extra contribution of the revised maps after reoptimizing everything else.

| Order | Shared | Shared + coordinates | Revised | Saved vs shared | Extra from maps |
|---:|---:|---:|---:|---:|---:|
| 256 | 59,878,784 | 59,561,088 | 59,033,600 | 1.41149% | 0.88563% |
| 512 | 397,816,832 | 393,823,488 | 391,713,536 | 1.53420% | 0.53576% |
| 1,024 | 2,698,199,552 | 2,663,168,256 | 2,654,728,448 | 1.61112% | 0.31691% |
| 2,048 | 18,487,498,496 | 18,263,074,560 | 18,229,315,328 | 1.39653% | 0.18485% |
| 3,072 | 56,851,338,960 | 56,339,307,216 | 56,263,348,944 | 1.03426% | 0.13482% |
| 4,096 | 124,418,138,080 | 124,418,138,080 | 124,316,860,384 | 0.08140% | 0.08140% |
| 4,608 | 176,067,790,992 | 174,614,031,504 | 174,430,946,448 | 0.92967% | 0.10485% |
| 6,144 | 373,914,132,192 | 367,757,504,864 | 367,689,986,400 | 1.66459% | 0.01836% |
| 8,192 | 828,847,594,752 | 818,668,243,840 | 818,331,470,720 | 1.26876% | 0.04114% |
| 12,288 | 2,451,811,837,056 | 2,424,049,753,536 | 2,423,292,014,016 | 1.16321% | 0.03126% |
| 16,384 | 5,415,044,124,160 | 5,338,416,569,344 | 5,337,069,476,864 | 1.43996% | 0.02523% |
| 21,297 | 11,259,885,816,243 | 11,076,355,232,582 | 11,075,448,193,350 | 1.63801% | 0.00819% |
| 21,504 | 11,847,649,191,656 | 11,661,237,649,768 | 11,661,237,649,768 | 1.57341% | 0.00000% |
| 32,768 | 36,872,222,043,136 | 36,295,943,091,712 | 36,245,676,042,752 | 1.69924% | 0.13849% |
| 59,319 | 183,998,462,337,180 | 181,619,982,242,514 | 181,619,982,242,514 | 1.29266% | 0.00000% |
| 65,536 | 225,726,100,001,920 | 221,844,838,650,112 | 221,836,248,715,520 | 1.72326% | 0.00387% |

At 21,504 the revised circuit chooses a 14-row grid with point side seven and outer base six. At 59,319 it uses a 23-row grid with point side nine and outer base three. In both cases its optimized price ties the shared version with three-point coordinates exactly. **The complex theorem compares against the shared Cartesian reference.** The revised real maps alone give no strict advantage at these two complex orders once the reference also has the three-point option. At 21,297 the revised optimizer uses a 21,296 core and unit tiles and saves 0.00819% over the shared version with coordinates.

## Reproduction

Use standard-library Python 3.11 or later. Run the commands separately. The first verifies the SHA-256 of the pinned compressed catalogue file. Omitting its source argument fetches that file. The other checks run offline and allocate price arrays instead of numerical matrices.

~~~sh
python3 -B -S four_maps.py --source /path/to/4x4x4_tensor.mpl.bz2
python3 -B -S practical_cover.py real
python3 -B -S practical_cover.py complex
python3 -B -S practical_cover.py prices
~~~

The [order-four checker](four_maps.py) constructs the addition and scaling circuits. The [range checker](practical_cover.py) uses the resulting operation counts with the [square formulas](transported.py), [batch search](broad_prices.py) and [integer induction checks](broad_cover.py). All guarantees are checked by integer inequalities. Percentage formatting is the only rounding in the tables.
