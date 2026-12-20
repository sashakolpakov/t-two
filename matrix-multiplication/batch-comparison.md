# What the new simultaneous products change at finite orders

To separate the contribution of the [new supports](centered.md) from the choice of blocking, [the calculator](batch_compare.py) minimizes twice over the same list of outer tensors, singleton circuits and padding choices. Only the available simultaneous formulas change. Each column counts input-dependent complex scalar multiplications for **one dense square matrix product**. Matrix sizes refer to the original order before any padding.

## Bilinear schedules

The reference has the five exact square batch formulas of [Solomonik and Bläser, Table 3](https://arxiv.org/pdf/2610.26563v2#page=29) with capacities 6, 14, 28, 38 and 105. The extended column adds 23, 24, 28 and 29 with the costs proved here. Both can use ordinary square compositions. No approximate or border-rank formula participates.

| Order | Reference | Extended | Reduction |
|---:|---:|---:|---:|
| 1,024 | 201,072,400 | 201,072,400 | 0% |
| 2,048 | 1,351,819,707 | 1,351,819,707 | 0% |
| 3,072 | 4,261,625,379 | 4,261,625,379 | 0% |
| 4,096 | 9,298,091,736 | 9,298,091,736 | 0% |
| 6,144 | 28,988,558,632 | 28,988,558,632 | 0% |
| 8,192 | 61,663,043,831 | 54,845,859,375 | 11.056% |
| 10,000 | 110,265,117,308 | 96,099,893,248 | 12.847% |
| 12,288 | 179,241,010,238 | 162,904,453,181 | 9.114% |
| 16,384 | 372,324,824,994 | 327,450,261,054 | 12.053% |
| 24,576 | 1,094,696,351,269 | 1,043,153,319,473 | 4.708% |
| 32,768 | 2,349,937,167,564 | 2,271,069,072,441 | 3.356% |
| 65,536 | 15,608,310,513,360 | 14,892,706,828,125 | 4.585% |

At 8,192 the selected outer tensor has 23 terms and submatrices of order 2,731, each padded to $14^3=2744$. At 16,384 both sides use the same 48 outer terms of order 4,096. The reference chooses one batch of 28, one of 14 and six singles. Two batches of 24 fill the entire list.

At 32,768 the smallest product count here uses three singletons, three batches of 24 and nine of 29. The [full arithmetic comparison](batch-linear.md) uses fourteen batches of 24 there, costing 2,292,151,827,378 products. It gives one explicit linear schedule and shares the 16,384 construction.

## Allowing mixed scalar products and a narrower core

Here both sides additionally have the previous mixed-input [calculator](counts.py) for singletons and as a whole-product alternative. They may also lower the order of the core to the preceding cube in each outer block if the resulting core has at least 90% of the requested side length. This is an explicit finite search range, with no assertion of optimality.

| Order | Reference | Extended | Reduction |
|---:|---:|---:|---:|
| 1,024 | 201,072,400 | 201,072,400 | 0% |
| 2,048 | 1,347,512,355 | 1,347,512,355 | 0% |
| 3,072 | 4,144,189,113 | 4,144,189,113 | 0% |
| 4,096 | 9,092,667,826 | 8,839,129,726 | 2.788% |
| 6,144 | 27,959,551,965 | 27,959,551,965 | 0% |
| 8,192 | 61,661,608,047 | 54,845,859,375 | 11.053% |
| 10,000 | 110,262,819,916 | 96,099,893,248 | 12.845% |
| 12,288 | 179,235,267,102 | 162,904,453,181 | 9.111% |
| 16,384 | 368,971,980,750 | 327,450,261,054 | 11.253% |
| 24,576 | 1,093,019,929,147 | 1,043,153,319,473 | 4.562% |
| 32,768 | 2,349,937,167,564 | 2,269,392,650,319 | 3.428% |
| 65,536 | 15,607,192,898,612 | 14,892,706,828,125 | 4.578% |

At 4,096, choose a 4,000-square core. Its 48 terms use two batches of 24 at $t=10$, costing 7,599,996,690 products. The remaining formats $(4096,96,4096)$, $(96,4000,4096)$ and $(4000,4000,96)$ cost 333,385,536, 458,212,520 and 447,534,980 products respectively. These costs use outer bases 48, 32 and 32 followed by Winograd's scalar pairing. For a rectangular $(a,b,c)$ scalar product the count used is
$$
\lfloor b/2\rfloor(ac+a+c)+(b\bmod2)ac.
$$
Indeed $(x_1+y_2)(x_2+y_1)-x_1x_2-y_1y_2=x_1y_1+x_2y_2$. Per inner pair, one mixed product is needed at each output entry and one pure correction for each row and each column. Only these terminal scalar operations need commutativity. This example makes no bilinear rank claim for the smaller count.

## Search and interpretation

The [outer bases](order-cover.md#a-finite-construction) and the recurrence $B$ there are common to both searches. For each $d$ we use $r_d$ products with inner order $q=\lceil n/d\rceil$. A batch of capacity $p$ and dimension $t^k$ uses the least $t$ with $t^k\ge q$. Charge its entire cost $c_p(q)$ even if some positions are unused. Each single costs $B(q)$ in the first comparison. The allowed mixed alternative may lower that cost in the second. The dynamic program uses
$$
F_q(0)=0,\qquad
F_q(s)=\min_p\big\{c_p(q)+F_q(\max(0,s-p))\big\}.
$$
Removing the first batch from any cover proves the recurrence. An option can be skipped if its best price per slot times $r_d$, together with the fringe, already reaches the current minimum. In the second comparison the smaller core, when admitted, uses $q'=(\lceil\sqrt[3]q\rceil-1)^3$ and its own batch prices. The fringe uses the same three disjoint rectangles as in the [interval proof](order-cover.md#closing-the-gaps-between-convenient-orders). Minimize each of their counts over the bases plus direct scalar pairing with no outer level.

Run `python3 -B batch_compare.py` to see all minimizing choices returned by the program, one per column and order. The two comparisons measure the incremental value of the additional formulas inside this family. The [uniform result](order-cover.md) uses the LITA-32 power law as its numerical reference and gives a separate proof of improvement over the earlier calculator. No uniform improvement over the full published batch menu is asserted. None of these counts measure GPU speed.
