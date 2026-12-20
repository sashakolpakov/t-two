# Choosing a different depth on part of a tensor decomposition

**Finite theorem.** At every integer order $256\le n\le16{,}384$, one
circuit for arbitrary dense matrices saves **at least 0.07% in each of
two counts**, linear operations $L$ and variable products $R$. At every
order $6{,}540\le n\le16{,}384$ both reductions are **at least 0.38%**.
The comparison holds for real and Cartesian complex matrices, against
the recorded minimizer of $L+R$ in the [179-step reference](double-lift.md#what-is-compared).
The [integer table](selected-pairs.tsv) gives the reference, both new
counts and a recipe for one circuit per row.

A linear gate is one real addition, subtraction or fixed nonunit scale.
Copies and signs are free. Both circuits pay for conversion, padding and
assembly using the same rules. The score is
$$
 \eta=\min\left\{\frac{L-L'}L,\frac{R-R'}R\right\}.
$$
For those fixed circuits the new one also saves at least $\eta$ in
$pL+qR$ for any nonnegative prices with $p+q>0$, by adding the two
weighted inequalities. A new optimization of the reference at each
price could change its circuit. The [subsequent proof](retained-orders.md)
covers every tie at equal prices, extends the guarantee to all
larger orders and improves the 6,540–16,384 interval to 1.16% real
and 1.13% complex with separate factors, or 1.28% complex allowing
mixed scalar gates.

Each line below summarizes the smaller percentage in each row, rounded
for display. At real 6,539 the same menu gives 0.29954%, so the stronger
interval cannot be extended one place to the left using this table.

| Field and interval | Orders | Minimum | Order at minimum | Median |
|---|---:|---:|---:|---:|
| Real 256–16,384 | 16,129 | 0.08974% | 4,648 | 0.85103% |
| Complex 256–16,384 | 16,129 | 0.07051% | 3,687 | 0.62351% |
| Real 6,540–16,384 | 9,845 | 0.48231% | 16,335 | 0.86678% |
| Complex 6,540–16,384 | 9,845 | 0.38682% | 14,724 | 0.61243% |

Through 4,096 the score improved strictly in 3,044 of 3,841 real rows
and 3,155 of 3,841 complex rows relative to the [earlier
selection](joint-savings.tsv). The other scores are unchanged.

## Why the algebra helps

A [common shear and potential](shear-potential.md) make an entire family of
border entries zero. They preserve all repeated directions on the ordinary
paths. The change reduces linear work at fixed rank. The next decision
is **how much of that saving to spend on removing products**. Taking
one more binary level everywhere can increase linear work beyond the
reference, even with a lower overall total.

For example, at real order 1,024 a free map of side 32 has 14,186
terms and 720 paths. Apply two common binary levels and finish with
side-eight leaves. Take an extra binary level on both directions of 35
unordered pairs. This selects 210 four-term paths. It removes
$840\cdot 7^2\cdot4^3=2{,}634{,}240$ products from this free circuit.
The reference started with six fewer terms, so the **net** product
saving is $2{,}634{,}240-6\cdot7^2\cdot8^3=2{,}483{,}712$.

| Real order 1,024 | Linear operations | Variable products |
|---|---:|---:|
| Reference | 535,427,392 | 355,747,840 |
| [Earlier selection](joint-savings.md#when-linear-operations-and-products-must-both-decrease) | 533,647,424 | 354,565,120 |
| New selection | 531,692,000 | 353,264,128 |

## The partial path rule

Use a [new base](shear_potential.py) of order $b=2d$, rank $r$, full
linear charge $a$ including transpose, and $e$ paths. Set
$M=r-e$. A path has four terms with one repeated direction in each
slot, hence three groups per slot. Count all other terms individually.
With $i$ common binary axes, direct leaf side $v$, $t=2^iv$ and
padded side $N=bt$, the common forward charges before test transpose are
$$
 F_0=(a-r+b^2)t^2+3iN^2/4,\qquad I_0=3(7^i-4^i)v^2M .
$$
The [binary changes](path-depth.md) commute with the base maps. Their
external stage acts on raw blocks and their internal stage on the $M$
groups. The first term of $F_0$ removes the old transpose correction.

Reserve the unordered pairs $\{i,i+2\bmod d\}$ for the border sums.
At the pin also exclude $\{0,1\}$. Order the remaining pairs by larger
endpoint first as a sorting key, then by smaller endpoint, both ascending.
Take both directions of the first $j$ pairs, touching $z$ distinct
labels. In the next pair take the first $h$ paths, $0\le h<6$, starting
with the three rotations in increasing direction. Use $h=0$ if there is
no next pair. Set $m=6j+h$.

Each complete pair normally presents 18 groups per slot. Delay the four
additions $E_{ji}+u_i$, $B_{ji}+u_j$ and their reversals, whose
operands occur among the other 14 groups or on the two diagonals.
These additions have no other uses on an eligible pair. Their diagonal
operands cost one transformed copy per touched label across all pairs.
Use unchanged copies elsewhere. For the last $h$ paths transform all
three groups of each path directly. Thus the extra external change
acts on
$$
 U=14j+z+3h
$$
wires per slot. Recreate the delayed sums at their original charge. The
checker traces each gate's signed operands and verifies every prefix.
Choosing whole paths preserves the three repeated directions both
inside and outside the selection.

Write $v=2k+f$ with $f=0$ or $1$. For the selected $4m$ terms apply
one more binary step to the leading cube of side $2k$. The retained
[fringe](binary-fringe.md) needs $kf$ operations per group and slot.
The extra bit's external change acts before the common internal
expansion. The latter commutes with it because it acts on other axes.
Define
$$
 \begin{aligned}
 F&=F_0+3\cdot4^i k^2 U,\\
 I&=I_0+3\cdot 7^i\cdot 3m(3k^2+kf),\\
 P&=7^i(rv^3-4mk^3).
 \end{aligned}
$$
For real data $(L',R')=(F+I+P-N^2,P)$. The $P-N^2$ correction
transposes the test by reversing the live linear circuit. For complex
data split after the delayed sums, before the common internal expansion.
All changed maps before the split are real linear. This gives
$$
 \begin{aligned}
 R'&=3P,\\
 L'&=2F+3I+3P-2N^2+\min(4Mt^2,3Mt^2+9N^2).
 \end{aligned}
$$
The minimum uses the [two coordinate choices](eisenstein.md), including
the external conversion. Both prices charge the full padded circuit.
A core replacement keeps the exact reference charge outside that core.

## Other choices at larger orders

The choice depends on the reference's structure. Two recipes explain
the results beyond the first few thousand rows.

* In a nested reference, replace the pinned maps wherever they appear,
  including inside shared paths. Each common binary axis multiplies a base
  saving by four. Inside a shared quartet the changed child maps run three
  times and all four product vectors remain. This is the
  [same accounting](joint-savings.md#spending-a-map-saving-on-larger-replacements)
  with the new base charge substituted once. In a group of $m$ direct
  real leaves of side $v$ at path depth $k$, one leading binary step
  of half-side $u=\lfloor v/2\rfloor$ saves $4^k u^3$ products and
  changes the linear count by $12\cdot3^k u^2-4^k u^3$. Use a prefix
  of the groups in increasing cost per saved product, testing the
  integer neighbors of the crossing in each group.
* In a [six-label cycle](cycle-eight.md) with digit length $t$ and
  point side $k$, use the uncut [cycle price](lane-grid.md) including
  odd weights and address reuse. The real point products are independent.
  The three-product complex split also gives independent real point
  products after conversion. If the uniform cycle uses $B$ real scalar
  products, there are $B/k^3$ real matrix products of order $k$. In $j$
  of those, replace the leading cube of side $2u$, $u=\lfloor k/2\rfloor$,
  by a binary formula. The product count decreases by $ju^3$ and the
  linear bill increases by $j(12-u)u^2$. Each changed point still
  supplies the same matrix to the outer sums. At real order 8,192 the
  chosen parameters are $(32,4,105842467)$.

## Reproduction

Run these sequentially from this directory with the Python standard library.

~~~sh
python3 -B -S check_pairs.py
python3 -B -S select_pairs.py
~~~

[The circuit checker](check_pairs.py) emits one slot at a time at every
even base from 10 through 64, pinned and free. It verifies stage counts,
the signed wire equalities and all eligible prefixes. At 10, 12 and 16
it compares every factor on dense integer examples with the explicit
conjugation and tests the transposed product over the rationals. Orders
40 and 60 test one common binary level with two selected pairs and two
additional paths, including the inverse changes on the odd fringe.
These examples test the implementation. The trilinear identities give
the proof for arbitrary inputs.

[The order checker](select_pairs.py) reconstructs the reference with
its priced path depths and an exact [border minimum](grid_isolation.py).
It checks the minimum by a second method every 1,024 orders and at
3,687 and 4,648. It expands each reference into its actual groups of
leaves and checks the total. It compares candidate scores by integers,
reprices the winning recipe and checks the table row for row. The
large-order checks use scalar formulas only.

* **pairs** lists the target side, $b$, pin flag, $i,v,j,h$. The target
  is the full order or the reference core. The search uses $0\le i\le6$,
  $3\le v\le15$ and padding of at most 5% and at most 128 entries.
  For increasing full-pair linear cost, test pair counts around the
  crossing and up to five more paths. Otherwise scan the eligible counts.
* **leaf** gives groups in the format side.depth.count. Only shared
  four-term paths contribute to depth.
* **cycle** lists $t,k,j$. For $3\le k\le17$ try the first two digit
  lengths with $2kt^2\ge n$. The code cross-checks each uncut price
  against the [three separate map charges](cycle_weights.py).
* **prior** keeps the last three columns of [the preceding
  table](joint-savings.tsv) through 4,096. Its recipes and regeneration
  command are [documented separately](joint-savings.md).

This is an existence proof by explicit choices. It does not certify
optimal circuits, a minimum rank, floating-point error or execution
speed on hardware.
